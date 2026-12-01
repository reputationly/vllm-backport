"""WP3: streaming W4A16 (gptq_marlin-compatible) converter for ERNIE-5.5.

只量化 **routed experts**（`block_sparse_moe.experts.<i>.w{1,2,3}.weight`），
其余张量原样透传（bf16/f32）。产物布局对齐 auto-gptq / gptq_marlin：

  <name>.qweight  [K/8, N] int32
  <name>.qzeros   [K/group, N/8] int32
  <name>.scales   [N, K/group] fp16
  config.json / quantize_config.json / model.safetensors.index.json

用法：
  python3 wp3_convert.py --out /tmp/w4a16 --shards 1      # 仅前 N 个输入 shard（验证用）
"""

import argparse
import json
import os
import re

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = "/root/Models/ERNIE-5.5-Flash-Base-BF16"
GROUP = 64
EXPERT_RE = re.compile(r"block_sparse_moe\.experts\.\d+\.w[123]\.weight$")


def quantize_asym(w: torch.Tensor, group: int = GROUP):
    n, k = w.shape
    v = w.view(n, k // group, group).float()
    mn, mx = v.amin(-1), v.amax(-1)
    step = ((mx - mn) / 15).clamp_min(1e-12)
    zp = (-mn / step).round().clamp(0, 15)
    q = ((v / step.unsqueeze(-1)) + zp.unsqueeze(-1)).round().clamp(0, 15).to(torch.int8)
    return q.reshape(n, k), step.to(torch.float16), zp.to(torch.int8)


def pack_qweight(q: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    v = q.to(torch.int32).view(n, k // 8, 8) << torch.arange(
        0, 32, 4, device=q.device, dtype=torch.int32
    )
    return v.sum(-1).to(torch.int32).t().contiguous()


def pack_qzeros(zp: torch.Tensor) -> torch.Tensor:
    n, kg = zp.shape
    v = zp.t().contiguous().to(torch.int32).view(kg, n // 8, 8) << torch.arange(
        0, 32, 4, device=zp.device, dtype=torch.int32
    )
    return v.sum(-1).to(torch.int32).contiguous()


def convert_shard(path: str, out: dict, stats: dict) -> None:
    with safe_open(path, framework="pt") as f:
        for key in f.keys():
            t = f.get_tensor(key)
            if t.dim() != 2 or not EXPERT_RE.search(key):
                out[key] = t
                continue
            q, scale, zp = quantize_asym(t)
            stem = key[: -len(".weight")]
            # compressed-tensors 约定命名（loader 按 weight_packed/scale/zero_point 找）
            out[stem + ".weight_packed"] = pack_qweight(q)
            out[stem + ".weight_zero_point"] = pack_qzeros(zp)
            out[stem + ".weight_scale"] = scale.contiguous()
            stats["n_quant"] += 1
            stats["params"] += t.numel()
            stats["err_sum"] += (
                (
                    (q.float().view(t.shape[0], -1, GROUP)
                     - zp.float().unsqueeze(-1)) * scale.float().unsqueeze(-1)
                ).reshape(t.shape) - t.float()
            ).norm().item() / t.float().norm().item()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--format", choices=("gptq", "ct"), default="ct")
    args = ap.parse_args()

    index = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))[: args.shards]
    os.makedirs(args.out, exist_ok=True)

    stats = {"n_quant": 0, "params": 0, "err_sum": 0.0}
    new_map = {}
    total = len(shards)
    written = 0
    for i, shard in enumerate(shards, start=1):
        out = {}
        convert_shard(os.path.join(SRC, shard), out, stats)
        out_name = f"model-{i:05d}-of-{total:05d}.safetensors"
        save_file(out, os.path.join(args.out, out_name), metadata={"format": "pt"})
        for key in out:
            new_map[key] = out_name
        written += sum(t.numel() * t.element_size() for t in out.values())
        del out
        if i % 8 == 0 or i == total:
            print(f"[progress] {i}/{total} shards, {written/2**30:.1f} GiB written", flush=True)
    json.dump(
        {"metadata": {"total_size": written}, "weight_map": new_map},
        open(os.path.join(args.out, "model.safetensors.index.json"), "w"),
    )

    cfg = json.load(open(os.path.join(SRC, "config.json")))
    if args.format == "gptq":
        # auto_gptq 只接受对称 4bit（实测：sym=False 会被拒绝）
        cfg["quantization_config"] = {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": GROUP,
            "sym": True,
            "desc_act": False,
            "checkpoint_format": "gptq",
        }
    else:
        # compressed-tensors 接受非对称（W4A16 g64 sym=False）
        cfg["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "int",
                        "strategy": "group",
                        "group_size": GROUP,
                        "symmetric": False,
                    },
                }
            },
        }
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    json.dump(
        {"bits": 4, "group_size": GROUP, "sym": args.format == "gptq", "desc_act": False},
        open(os.path.join(args.out, "quantize_config.json"), "w"),
    )

    size = written
    print(f"shards={len(shards)} quantized_tensors={stats['n_quant']} "
          f"params={stats['params']/1e9:.2f}B")
    if stats["n_quant"]:
        print(f"mean relative error over quantized tensors: {stats['err_sum']/stats['n_quant']:.3%}")
    print(f"output size: {size/2**30:.2f} GiB  ({len(new_map)} tensors) -> {args.out}")

    back = safe_open(os.path.join(args.out, out_name), framework="pt")
    qk = next((k for k in back.keys() if k.endswith(".qweight")), None)
    if qk:
        qw = back.get_tensor(qk)
        print(f"readback ok: {qk} {tuple(qw.shape)} {qw.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
