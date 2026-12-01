"""WP2a: fp8_sm80 encoder vs torch's fp8e4m3fn cast (bit-exact claim).

fork 的 vllm/v1/attention/ops/fp8_sm80.py 声称其编码器
"bit-exact with x.to(tl.float8e4nv) / torch.Tensor.to(torch.float8_e4m3fn)
(satfinite semantics)"。A100 上 DSA indexer 与稀疏 SWA 的反量化都依赖它，
这里用 torch 的 cast 当参考验证这条声明。
"""

import torch
import triton
import triton.language as tl

from vllm.v1.attention.ops.fp8_sm80 import _encode_e4m3fn_u8

BLOCK = 1024


@triton.jit
def _enc_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    x = tl.load(x_ptr + off, mask=mask, other=0.0)
    u = _encode_e4m3fn_u8(x)
    tl.store(o_ptr + off, u, mask=mask)


def check(vals: torch.Tensor, label: str) -> float:
    vals = vals.contiguous().cuda().float()
    n = vals.numel()
    out = torch.empty(n, dtype=torch.uint8, device="cuda")
    _enc_kernel[(triton.cdiv(n, BLOCK),)](vals, out, n, BLOCK=BLOCK)
    ref = vals.to(torch.float8_e4m3fn).view(torch.uint8)
    bad = (out != ref).nonzero().flatten()
    frac = 1.0 - bad.numel() / n
    print(f"{label:22s} n={n:<8d} bit-exact={frac:.6f} mismatches={bad.numel()}")
    if bad.numel():
        idx = bad[:5]
        for i in idx.tolist():
            print(f"   x={vals[i].item():.9g} kernel={out[i].item()} torch={ref[i].item()}")
    return frac


def main() -> int:
    torch.manual_seed(0)
    acc = []
    acc.append(check(torch.randn(1 << 20), "randn"))
    acc.append(check(torch.randn(1 << 20) * 100.0, "randn*100"))
    acc.append(check(torch.randn(1 << 16) * 1e-3, "randn*1e-3 (subnormal)"))
    edges = torch.tensor(
        [0.0, -0.0, 448.0, -448.0, 449.0, 1e9, -1e9, 1e-9, -1e-9,
         2.0 ** -9, 2.0 ** -10, 0.5, 1.5, 2.5, 3.5, 448.0 * 1.0000001],
        dtype=torch.float32,
    )
    acc.append(check(edges, "edge values"))
    worst = min(acc)
    ok = worst == 1.0
    print(f"WORST_BITEXACT={worst:.6f} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
