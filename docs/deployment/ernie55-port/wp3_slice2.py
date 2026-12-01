"""Build a real-weight W4A16 (compressed-tensors) slice, streaming per layer.

每层转换完立即落盘并释放，常驻内存与层数无关（仍建议先用 --probe 看 VmHWM）。
"""

import argparse
import json
import os
import re
import resource
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP = 64
EXPERT_RE = re.compile(r"block_sparse_moe\.experts\.\d+\.w[123]\.weight$")


def q_pack(w):
    n, k = w.shape
    v = w.view(n, k // GROUP, GROUP).float()
    mn, mx = v.amin(-1), v.amax(-1)
    step = ((mx - mn) / 15).clamp_min(1e-12)
    zp = (-mn / step).round().clamp(0, 15)
    q = ((v / step.unsqueeze(-1)) + zp.unsqueeze(-1)).round().clamp(0, 15).to(torch.int8)
    qi = q.reshape(n, k).to(torch.int32).reshape(n, k // 8, 8) << torch.arange(
        0, 32, 4, dtype=torch.int32
    )
    qw = qi.sum(-1).to(torch.int32).t().contiguous()
    zi = zp.t().contiguous().to(torch.int32).view(k // GROUP, n // 8, 8) << torch.arange(
        0, 32, 4, dtype=torch.int32
    )
    qz = zi.sum(-1).to(torch.int32).contiguous()
    return qw, step.to(torch.float16), qz


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.environ.get("ERNIE_SRC", "/models/Models/ERNIE-5.5-Flash-Base-BF16"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()

    idx = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))["weight_map"]
    os.makedirs(args.out, exist_ok=True)
    n_layers = 1 if args.probe else args.layers
    new_map, total = {}, 0

    def emit(name, out, i, n):
        fn = f"model-{i:05d}-of-{n:05d}.safetensors"
        save_file(out, os.path.join(args.out, fn), metadata={"format": "pt"})
        for k in out:
            new_map[k] = fn

    def fetch(key):
        with safe_open(os.path.join(args.src, idx[key]), framework="pt") as f:
            return f.get_tensor(key)

    # shard 0: embed / final norm / lm_head
    out = {}
    for key in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
        if key in idx:
            out[key] = fetch(key).contiguous()
    emit(None, out, 0, n_layers + 1)
    total += sum(t.numel() * t.element_size() for t in out.values())
    del out

    for layer in range(n_layers):
        out, nq = {}, 0
        for key in [k for k in idx if k.startswith(f"model.layers.{layer}.")]:
            t = fetch(key)
            if t.dim() == 2 and EXPERT_RE.search(key) and t.shape[1] % GROUP == 0 and t.shape[0] % 8 == 0:
                qw, sc, qz = q_pack(t)
                stem = key[: -len(".weight")]
                out[stem + ".weight_packed"] = qw
                out[stem + ".weight_scale"] = sc.contiguous()
                out[stem + ".weight_zero_point"] = qz
                nq += 1
            else:
                out[key] = t.contiguous()
        emit(None, out, layer + 1, n_layers + 1)
        total += sum(x.numel() * x.element_size() for x in out.values())
        print(f"layer {layer}: {len(out)} tensors ({nq} quantized), "
              f"peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MiB", flush=True)
        del out

    json.dump({"metadata": {"total_size": total}, "weight_map": new_map},
              open(os.path.join(args.out, "model.safetensors.index.json"), "w"))

    cfg = json.load(open(os.path.join(args.src, "config.json")))
    cfg["num_hidden_layers"] = n_layers
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors", "format": "pack-quantized",
        "config_groups": {"group_0": {"targets": ["Linear"],
            "weights": {"num_bits": 4, "type": "int", "strategy": "group",
                        "group_size": GROUP, "symmetric": False}}}}
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        p = os.path.join(args.src, f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(args.out, f))
    print(f"done: {len(new_map)} tensors, {total/2**20:.0f} MiB, "
          f"peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
