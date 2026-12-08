"""mHC pre block: tilelang kernel vs the fork's independent torch implementation.

The plugin's own mHC entry points were replaced by the fork's (`_patch_mhc`
rebinds them), so the numbers have to be re-proven. `vllm/model_executor/kernels/
mhc/torch.py` is an independent implementation of the same contract, which makes
it a good reference: same inputs in, compare the three outputs.
"""

from __future__ import annotations

import argparse

import torch

HIDDEN = 4096
HC_MULT = 4


def report(name: str, ref: torch.Tensor, got: torch.Tensor) -> None:
    a, b = ref.float(), got.float()
    err = (a - b).abs()
    scale = b.abs().max().clamp(min=1e-6)
    print(f"{name:16s} shape={tuple(b.shape)} max|d|={err.max().item():.3e} "
          f"mean|d|={err.mean().item():.3e} rel={(err / scale).max().item():.3e} "
          f"scale={b.abs().max().item():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=64)
    args = ap.parse_args()
    T = args.tokens
    hc_mult = HC_MULT
    hc3 = hc_mult * 2 + hc_mult * hc_mult  # pre, post, comb mixers

    from vllm.model_executor.kernels.mhc.tilelang import mhc_pre_tilelang
    from vllm.model_executor.kernels.mhc.torch import mhc_pre_torch

    torch.manual_seed(0)
    dev = "cuda"
    residual = torch.randn(T, hc_mult, HIDDEN, dtype=torch.bfloat16, device=dev) * 0.1
    fn = torch.randn(hc3, hc_mult * HIDDEN, dtype=torch.float32, device=dev) * 0.02
    hc_scale = torch.rand(3, dtype=torch.float32, device=dev) + 0.5
    hc_base = torch.randn(hc3, dtype=torch.float32, device=dev) * 0.1
    norm_weight = (torch.rand(HIDDEN, dtype=torch.bfloat16, device=dev) + 0.5)
    kwargs = dict(
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=1.0,
        sinkhorn_repeat=3,
    )

    k_post, k_comb, k_in = mhc_pre_tilelang(
        residual, fn, hc_scale, hc_base, **kwargs, norm_weight=norm_weight, norm_eps=1e-6
    )
    t_post, t_comb, t_in = mhc_pre_torch(residual, fn, hc_scale, hc_base, **kwargs)

    report("post_mix", t_post, k_post)
    report("comb_mix", t_comb, k_comb)
    # `layer_input` differs by construction: the tilelang variant fuses an RMSNorm
    # (norm_weight), the torch one does not take it, so compare against a manual
    # RMSNorm applied to the torch output.
    var = t_in.float().pow(2).mean(-1, keepdim=True)
    ref_in = (t_in.float() * torch.rsqrt(var + 1e-6) * norm_weight.float()).to(torch.bfloat16)
    report("layer_input", ref_in, k_in)

    # Sinkhorn rows/cols should be (near) doubly stochastic; a broken mixer shows up
    # as rows that no longer sum to 1.
    rs = k_comb.float().sum(-1)
    cs = k_comb.float().sum(-2)
    print(f"comb_mix row sums: mean={rs.mean().item():.4f} max|1-rs|={ (rs - 1).abs().max().item():.3e}")
    print(f"comb_mix col sums: mean={cs.mean().item():.4f} max|1-cs|={ (cs - 1).abs().max().item():.3e}")


if __name__ == "__main__":
    main()
