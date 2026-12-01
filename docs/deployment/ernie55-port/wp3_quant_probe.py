"""WP3 probe: measure weight-quantization error on REAL ERNIE expert tensors.

Samples routed-expert weights across layers/experts/projections and reports the
relative Frobenius error of each candidate scheme against the BF16 master.
No GPU needed; reads only the sampled tensors from the NFS checkpoint.
"""

import json
import os
import re

import torch
from safetensors import safe_open

ROOT = "/root/Models/ERNIE-5.5-Flash-Base-BF16"
INDEX = json.load(open(os.path.join(ROOT, "model.safetensors.index.json")))["weight_map"]

LAYERS = (1, 20, 42)
EXPERTS = (0, 255, 511)
PROJS = ("w1", "w2", "w3")


def fetch(key: str) -> torch.Tensor:
    with safe_open(os.path.join(ROOT, INDEX[key]), framework="pt") as f:
        return f.get_tensor(key)


def q_sym(w: torch.Tensor, gs: int, bits: int) -> torch.Tensor:
    q = 2 ** (bits - 1) - 1
    v = w.view(w.shape[0], -1, gs)
    mx = v.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    return ((v / (mx / q)).round().clamp(-q - 1, q) * (mx / q)).reshape(w.shape)


def q_asym(w: torch.Tensor, gs: int, bits: int) -> torch.Tensor:
    v = w.view(w.shape[0], -1, gs)
    step = ((v.amax(-1, keepdim=True) - v.amin(-1, keepdim=True)) / (2**bits - 1)).clamp_min(
        1e-12
    )
    z = v.amin(-1, keepdim=True) + step * (2 ** (bits - 1) - 1)
    lo = -(2 ** (bits - 1))
    hi = 2 ** (bits - 1) - 1
    return (((v - z) / step).round().clamp(lo, hi) * step + z).reshape(w.shape)


def q_fp8_block128(w: torch.Tensor) -> torch.Tensor:
    """Reproduce the official recipe: 2^ceil(log2(amax/448)) per 128x128 block."""
    n, k = w.shape
    v = w.view(n // 128, 128, k // 128, 128)
    amax = v.abs().amax(dim=(1, 3), keepdim=True)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    return (v / scale).to(torch.float8_e4m3fn).float().mul(scale).reshape(n, k)


SCHEMES = {
    "fp8_blk128 (official)": q_fp8_block128,
    "W8 g128 sym": lambda w: q_sym(w, 128, 8),
    "W8 g128 asym": lambda w: q_asym(w, 128, 8),
    "W4 g128 sym": lambda w: q_sym(w, 128, 4),
    "W4 g128 asym": lambda w: q_asym(w, 128, 4),
    "W4 g64 sym": lambda w: q_sym(w, 64, 4),
    "W4 g64 asym": lambda w: q_asym(w, 64, 4),
}


def main() -> int:
    stats = {k: [] for k in SCHEMES}
    n_tensors = 0
    for layer in LAYERS:
        for exp in EXPERTS:
            for proj in PROJS:
                key = f"model.layers.{layer}.block_sparse_moe.experts.{exp}.{proj}.weight"
                if key not in INDEX:
                    continue
                w = fetch(key).to(torch.float32)
                n_tensors += 1
                print(f"{key}  shape={tuple(w.shape)}  absmean={w.abs().mean():.4e}")
                for name, fn in SCHEMES.items():
                    rel = ((fn(w) - w).norm() / w.norm()).item()
                    stats[name].append(rel)

    print(f"\n== {n_tensors} tensors, relative Frobenius error vs BF16 master ==")
    print(f"{'scheme':24s} {'mean':>8s} {'max':>8s}")
    for name, vals in stats.items():
        t = torch.tensor(vals)
        print(f"{name:24s} {t.mean():8.3%} {t.max():8.3%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
