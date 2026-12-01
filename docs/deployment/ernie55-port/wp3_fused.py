"""Build a real-weight W4A16 slice with **fused packed expert** layout.

Marlin 期望的专家布局（见 compressed_tensors_moe_wna16.get_weight_shape）:
  w13_weight_packed [E, H/pack, 2I], w13_scale [E, H/g, 2I], w13_zp [E, H/g, 2I/pack]
  w2_weight_packed  [E, I/pack, H],  w2_scale  [E, I/g, H],  w2_zp  [E, I/g, H/pack]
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


FLIP = os.environ.get("ERNIE_NIBBLE_FLIP") == "1"


def pack_rows(q: torch.Tensor) -> torch.Tensor:
    """q [N, K] int8 -> [K/8, N] int32。"""
    shifts = (
        torch.arange(28, -1, -4, dtype=torch.int32)
        if FLIP
        else torch.arange(0, 32, 4, dtype=torch.int32)
    )
    n, k = q.shape
    v = q.to(torch.int32).view(n, k // 8, 8) << shifts
    return v.sum(-1).to(torch.int32).t().contiguous()


def quant(w: torch.Tensor, sym: bool = False):
    """w [N, K] -> (q [N,K] uint4, scale [N,K/g] fp16, zp [N,K/g] int8)"""
    n, k = w.shape
    v = w.view(n, k // GROUP, GROUP).float()
    if sym:
        amax = v.abs().amax(-1).clamp_min(1e-12)
        step = amax / 7.0
        zp = torch.full_like(step, 8)
    else:
        mn, mx = v.amin(-1), v.amax(-1)
        step = ((mx - mn) / 15).clamp_min(1e-12)
        zp = (-mn / step).round().clamp(0, 15)
    q = ((v / step.unsqueeze(-1)) + zp.unsqueeze(-1)).round().clamp(0, 15).to(torch.int8)
    return q.reshape(n, k), step.to(torch.float16), zp.to(torch.int8)


def pack_zp(zp: torch.Tensor) -> torch.Tensor:
    """zp [N, K/g] -> [K/g, N/8] int32。"""
    n, kg = zp.shape
    shifts = (
        torch.arange(28, -1, -4, dtype=torch.int32)
        if FLIP
        else torch.arange(0, 32, 4, dtype=torch.int32)
    )
    v = zp.t().contiguous().to(torch.int32).view(kg, n // 8, 8) << shifts
    return v.sum(-1).to(torch.int32).contiguous()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/models/Models/ERNIE-5.5-Flash-Base-BF16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--sym", action="store_true")
    args = ap.parse_args()

    idx = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))["weight_map"]
    os.makedirs(args.out, exist_ok=True)
    new_map, total = {}, 0

    def fetch(key):
        with safe_open(os.path.join(args.src, idx[key]), framework="pt") as f:
            return f.get_tensor(key)

    def emit(out, i, n):
        fn = f"model-{i:05d}-of-{n:05d}.safetensors"
        save_file(out, os.path.join(args.out, fn), metadata={"format": "pt"})
        for k in out:
            new_map[k] = fn

    out = {}
    for key in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
        if key in idx:
            out[key] = fetch(key).contiguous()
    emit(out, 0, args.layers + 1)
    total += sum(t.numel() * t.element_size() for t in out.values())
    del out

    for layer in range(args.layers):
        out, nq = {}, 0
        pref = f"model.layers.{layer}."
        keys = [k for k in idx if k.startswith(pref)]
        experts = sorted(
            {int(m.group(1)) for k in keys if (m := re.search(r"experts\.(\d+)\.", k))}
        )
        for key in keys:
            if re.search(r"experts\.\d+\.w[123]\.weight$", key):
                continue  # routed experts：融合后统一处理
            if re.search(r"shared_experts\.w[123]\.weight$", key):
                continue  # shared experts：量化后单独输出
            out[key] = fetch(key).contiguous()
        if experts:
            w1 = torch.stack([fetch(f"{pref}block_sparse_moe.experts.{e}.w1.weight") for e in experts])
            w3 = torch.stack([fetch(f"{pref}block_sparse_moe.experts.{e}.w3.weight") for e in experts])
            w2 = torch.stack([fetch(f"{pref}block_sparse_moe.experts.{e}.w2.weight") for e in experts])
            e, i_, h = w13_h = w1.shape
            w13 = torch.cat([w1, w3], dim=1)  # [E, 2I, H]
            for name, w in (("w13", w13), ("w2", w2)):
                n_dim, k_dim = w.shape[1], w.shape[2]
                qs, ss, zs = [], [], []
                for ei in range(w.shape[0]):
                    q, s, z = quant(w[ei], sym=args.sym)
                    qs.append(pack_rows(q).t())  # -> [N, K/8] 便于后续转置
                    ss.append(s)
                    zs.append(pack_zp(z))
                qw = torch.stack(qs).transpose(1, 2).contiguous()  # [E, K/8, N]
                sc = torch.stack(ss).contiguous()                  # [E, N, K/g]
                zp = torch.stack(zs).contiguous()                  # [E, K/g, N/8]
                base = f"{pref}block_sparse_moe.experts.routed_experts.{name}_weight"
                out[base + "_packed"] = qw
                out[base.replace("_weight", "") + "_weight_scale"] = sc.transpose(1, 2).contiguous()
                out[base.replace("_weight", "") + "_weight_zero_point"] = zp
                nq += 3
        shared = {
            n: [k for k in keys if k.endswith(f"shared_experts.{n}.weight")]
            for n in ("w1", "w3", "w2")
        }
        if shared["w1"] and shared["w3"] and shared["w2"]:
            gu = torch.cat([fetch(shared["w1"][0]), fetch(shared["w3"][0])], dim=0)  # [2I, H]
            dn = fetch(shared["w2"][0])  # [H, I]
            for tag, w in (("gate_up_proj", gu), ("down_proj", dn)):
                q, sc, zp = quant(w, sym=args.sym)
                base = f"{pref}block_sparse_moe.shared_experts.{tag}"
                out[base + ".weight_packed"] = pack_rows(q).t().contiguous()   # [N, K/8]
                out[base + ".weight_scale"] = sc.contiguous()                  # [N, K/g]
                out[base + ".weight_shape"] = torch.tensor(list(w.shape), dtype=torch.int64)
                nq += 3
        emit(out, layer + 1, args.layers + 1)
        total += sum(x.numel() * x.element_size() for x in out.values())
        print(f"layer {layer}: {len(out)} tensors ({nq} fused-quant), "
              f"peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MiB", flush=True)
        del out

    json.dump({"metadata": {"total_size": total}, "weight_map": new_map},
              open(os.path.join(args.out, "model.safetensors.index.json"), "w"))
    cfg = json.load(open(os.path.join(args.src, "config.json")))
    cfg["num_hidden_layers"] = args.layers
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors", "format": "pack-quantized",
        "config_groups": {"group_0": {"targets": ["re:.*experts.*"],
            "weights": {"num_bits": 4, "type": "int", "strategy": "group",
                        "group_size": GROUP, "symmetric": bool(args.sym)}}}}
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        p = os.path.join(args.src, f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(args.out, f))
    print(f"done: {len(new_map)} tensors {total/2**20:.0f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
