"""WP2a: mHC pre-block kernel vs torch reference on REAL ERNIE-5.5 weights.

Machine-independent ground truth: the fork ships both a tilelang kernel and a
pure-torch reference with identical signatures; feeding them the released
weights tells us whether the kernel path we rely on is numerically sound.
"""

import json
import os

import torch
from safetensors import safe_open
from vllm.model_executor.kernels.mhc.tilelang import mhc_pre_tilelang
from vllm.model_executor.kernels.mhc.torch import mhc_pre_torch

ROOT = "/root/Models/ERNIE-5.5-Flash-Base-BF16"
P = "model.layers.0.mlp_hyper_connection."
_INDEX = json.load(open(os.path.join(ROOT, "model.safetensors.index.json")))["weight_map"]


def fetch(key: str, dev: str) -> torch.Tensor:
    shard = os.path.join(ROOT, _INDEX[key])
    with safe_open(shard, framework="pt", device=dev) as f:
        return f.get_tensor(key)


def main() -> int:
    dev = "cuda:0"
    fn = fetch(P + "mapping_proj.weight", dev).to(torch.float32)
    base = fetch(P + "bias", dev).to(torch.float32)
    alpha = torch.stack(
        [
            fetch(P + "alpha_pre", dev).flatten(),
            fetch(P + "alpha_post", dev).flatten(),
            fetch(P + "alpha_res", dev).flatten(),
        ]
    ).flatten().to(torch.float32)
    print("fn", tuple(fn.shape), "base", tuple(base.shape), "alpha", alpha.tolist())

    hc_mult = 4
    hidden = fn.shape[0] // hc_mult
    fn_t = fn.t().contiguous()  # [hc_mult3, hc_mult*hidden]
    print("hidden =", hidden, "| hc_mult3 =", fn_t.shape[0])

    torch.manual_seed(0)
    tokens = 64
    residual = (torch.randn(tokens, hc_mult, hidden, device=dev) * 0.02).to(
        torch.bfloat16
    )

    args = (residual, fn_t, alpha, base, 1e-6, 1e-6, 1e-6, 2.0, 20)
    ref = mhc_pre_torch(*args)
    ker = mhc_pre_tilelang(*args)

    names = ("post_mix", "comb_mix", "layer_input")
    worst = 0.0
    for name, r, k in zip(names, ref, ker):
        rf, kf = r.float(), k.float()
        dmax = (rf - kf).abs().max().item()
        denom = rf.abs().max().clamp_min(1e-6).item()
        rel = dmax / denom
        worst = max(worst, rel)
        print(
            f"{name:12s} shape={tuple(r.shape)} max_abs={dmax:.3e} "
            f"max_rel={rel:.3e} ref_absmax={denom:.3e}"
        )
    print(f"WORST_REL={worst:.3e} -> {'PASS' if worst < 1e-2 else 'FAIL'}")
    return 0 if worst < 1e-2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
