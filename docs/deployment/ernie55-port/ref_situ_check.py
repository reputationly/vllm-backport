"""WP2a: SiTU-GLU activation kernel vs the CUDA reference formula.

ERNIE-5.5 的关键非线性：hidden_act=situ, activation_situ_beta=4.0,
activation_situ_linear_beta=25.0。公式取自 fork 的
csrc/libtorch_stable/activation_kernels.cu:478-497:

    gate_out = (0.5*beta) * tanh(g/beta) * (1 + tanh(g/2))   # = beta*tanh(g/beta)*sigmoid(g)
    up_out   = linear_beta * tanh(u/linear_beta)             # linear_beta > 0
    out      = gate_out * up_out
"""

import torch

BETA = 4.0
LINEAR_BETA = 25.0
D = 2048
TOKENS = 512


def ref_situ(x: torch.Tensor) -> torch.Tensor:
    g = x[:, :D].float()
    u = x[:, D:].float()
    gate_out = (0.5 * BETA) * torch.tanh(g / BETA) * (1.0 + torch.tanh(g * 0.5))
    up_out = LINEAR_BETA * torch.tanh(u / LINEAR_BETA)
    return gate_out * up_out


def kernel_situ(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(TOKENS, D, dtype=x.dtype, device=x.device)
    torch.ops._C.situ_and_mul(out, x, BETA, LINEAR_BETA)
    return out


def check(scale: float, dtype: torch.dtype) -> float:
    torch.manual_seed(0)
    x = (torch.randn(TOKENS, 2 * D, device="cuda") * scale).to(dtype)
    got = kernel_situ(x).float()
    want = ref_situ(x)
    dmax = (got - want).abs().max().item()
    denom = want.abs().max().clamp_min(1e-6).item()
    rel = dmax / denom
    print(
        f"scale={scale:<5} dtype={str(dtype):15s} max_abs={dmax:.3e} "
        f"max_rel={rel:.3e} ref_absmax={denom:.3e}"
    )
    return rel


def main() -> int:
    worst = max(
        check(1.0, torch.bfloat16),
        check(8.0, torch.bfloat16),
        check(1.0, torch.float16),
    )
    ok = worst < 1e-2
    print(f"WORST_REL={worst:.3e} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
