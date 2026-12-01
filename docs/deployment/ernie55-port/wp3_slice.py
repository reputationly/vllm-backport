"""Build a 4-layer W4A16 (compressed-tensors) slice from the real BF16 checkpoint.

用于快速验证"真实量化权重 -> Marlin -> 出 token"，不必传输 157 GB 全量产物。
"""

import argparse
import json
import os
import re
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = os.environ.get("ERNIE_SRC", "/root/Models/ERNIE-5.5-Flash-Base-BF16")
GROUP = 64
EXPERT_RE = re.compile(r"block_sparse_moe\.experts\.\d+\.w[123]\.weight$")


def quantize(w):
    n, k = w.shape
    v = w.view(n, k // GROUP, GROUP).float()
    mn, mx = v.amin(-1), v.amax(-1)
    step = ((mx - mn) / 15).clamp_min(1e-12)
    zp = (-mn / step).round().clamp(0, 15)
    q = ((v / step.unsqueeze(-1)) + zp.unsqueeze(-1)).round().clamp(0, 15).to(torch.int8)
    return q.reshape(n, k), step.to(torch.float16), zp.to(torch.int8)


def pack_q(w):
    n, k = w.shape
    v = w.to(torch.int32).view(n, k // 8, 8) << torch.arange(0, 32, 4, dtype=torch.int32)
    return v.sum(-1).to(torch.int32).t().contiguous()


def pack_z(zp):
    n, kg = zp.shape
    v = zp.t().contiguous().to(torch.int32).view(kg, n // 8, 8) << torch.arange(0, 32, 4, dtype=torch.int32)
    return v.sum(-1).to(torch.int32).contiguous()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    args = ap.parse_args()

    idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
    keep = [k for k in idx if k.startswith("model.layers.") and int(k.split(".")[2]) < args.layers]
    keep += ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    print(f"tensors to convert: {len(keep)}")

    out, n_q, nerr = {}, 0, []
    for key in keep:
        with safe_open(os.path.join(SRC, idx[key]), framework="pt") as f:
            t = f.get_tensor(key)
        if t.dim() == 2 and EXPERT_RE.search(key) and t.shape[1] % GROUP == 0 and t.shape[0] % 8 == 0:
            q, s, z = quantize(t)
            stem = key[: -len(".weight")]
            out[stem + ".weight_packed"] = pack_q(q)
            out[stem + ".weight_zero_point"] = pack_z(z)
            out[stem + ".weight_scale"] = s.contiguous()
            n_q += 1
            nerr.append(((q.float().view(t.shape[0], -1, GROUP) - z.float().unsqueeze(-1))
                         * s.float().unsqueeze(-1)).reshape(t.shape) - t.float())
        else:
            out[key] = t.contiguous()

    os.makedirs(args.out, exist_ok=True)
    shard = "model-00001-of-00001.safetensors"
    save_file(out, os.path.join(args.out, shard), metadata={"format": "pt"})
    json.dump({"metadata": {}, "weight_map": {k: shard for k in out}},
              open(os.path.join(args.out, "model.safetensors.index.json"), "w"))

    cfg = json.load(open(os.path.join(SRC, "config.json")))
    cfg["num_hidden_layers"] = args.layers
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors", "format": "pack-quantized",
        "config_groups": {"group_0": {"targets": ["Linear"],
            "weights": {"num_bits": 4, "type": "int", "strategy": "group",
                        "group_size": GROUP, "symmetric": False}}}}
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    json.dump({"bits": 4, "group_size": GROUP, "sym": False},
              open(os.path.join(args.out, "quantize_config.json"), "w"))
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        p = os.path.join(SRC, f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(args.out, f))

    size = sum(t.numel() * t.element_size() for t in out.values())
    if nerr:
        err = sum(e.norm().item() ** 2 for e in nerr) ** 0.5
        base = sum(1.0 for _ in nerr)
        print(f"quantized {n_q} expert tensors")
    print(f"wrote {len(out)} tensors {size/2**20:.0f} MiB -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
