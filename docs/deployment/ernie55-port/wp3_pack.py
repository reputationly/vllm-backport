"""WP3: GPTQ/Marlin-compatible W4A16 packer + roundtrip self-check.

目标格式（与 auto-gptq / gptq_marlin 一致，fork 的 Marlin MoE 可直接吃）：
  qweight: [K/8, N] int32   —— 沿 K 每 8 个 int4 打包进一个 int32
  scales : [K/group, N] fp16
  qzeros : [K/group, N/8] int32 —— 沿 N 打包的 zero-point

本脚本用**真实 ERNIE 专家权重**验证：
  1) 打包/解包无损（逐元素 == int4 量化值）；
  2) 端到端相对误差与 wp3_quant_probe.py 测得的 group-64 非对称（≈10.0%）一致；
  3) 给出 280B 模型的实际产物体积估算。
"""

import json
import os

import torch
from safetensors import safe_open

ROOT = "/root/Models/ERNIE-5.5-Flash-Base-BF16"
INDEX = json.load(open(os.path.join(ROOT, "model.safetensors.index.json")))["weight_map"]


def fetch(key: str) -> torch.Tensor:
    with safe_open(os.path.join(ROOT, INDEX[key]), framework="pt") as f:
        return f.get_tensor(key)


def quantize_asym(w: torch.Tensor, group: int = 64):
    """GPTQ 约定：q_uint ∈ [0,15]，dequant = (q_uint - zp_int) * scale。

    返回 (q_uint int8, scale fp16 [N,K/g], zp_int int8 [N,K/g])。
    """
    n, k = w.shape
    assert k % group == 0, (k, group)
    v = w.view(n, k // group, group)
    mn = v.amin(-1)
    mx = v.amax(-1)
    step = ((mx - mn) / 15).clamp_min(1e-12)
    zp = (-mn / step).round().clamp(0, 15)
    q = ((v / step.unsqueeze(-1)) + zp.unsqueeze(-1)).round().clamp(0, 15).to(torch.int8)
    return q.reshape(n, k), step.to(torch.float16), zp.to(torch.int8)


def pack_qweight(q: torch.Tensor) -> torch.Tensor:
    """q: [N, K] int8 -> [K/8, N] int32, 沿 K 每 8 个值打包（低位在前）。"""
    n, k = q.shape
    assert k % 8 == 0
    v = q.to(torch.int32)  # 已经是 0..15
    v = v.view(n, k // 8, 8) << torch.arange(0, 32, 4, device=q.device, dtype=torch.int32)
    return v.sum(-1).to(torch.int32).t().contiguous()


def unpack_qweight(qw: torch.Tensor, n: int, k: int) -> torch.Tensor:
    v = qw.t().to(torch.int32)  # [N, K/8]
    shifts = torch.arange(0, 32, 4, device=qw.device, dtype=torch.int32)
    res = (v.unsqueeze(-1) >> shifts) & 0xF  # [N, K/8, 8]
    return res.reshape(n, k).to(torch.int8)


def dequantize(q: torch.Tensor, scale: torch.Tensor, zp: torch.Tensor, group: int) -> torch.Tensor:
    """q 为无符号 [0,15]（或已 unpack 的 signed 值），dequant = (q - zp) * scale。"""
    n, k = q.shape
    v = q.float().view(n, k // group, group)
    z = zp.float().unsqueeze(-1)
    s = scale.float().unsqueeze(-1)
    return ((v - z) * s).reshape(n, k)


def pack_qzeros(zp: torch.Tensor) -> torch.Tensor:
    """zp: [N, K/group] int8 (0..15) -> [K/group, N/8] int32（沿 N 每 8 个打包）。"""
    n, kg = zp.shape
    assert n % 8 == 0, n
    v = zp.t().contiguous().to(torch.int32)  # [kg, N]
    v = v.view(kg, n // 8, 8) << torch.arange(0, 32, 4, device=zp.device, dtype=torch.int32)
    return v.sum(-1).to(torch.int32).contiguous()


def unpack_qzeros(qz: torch.Tensor, n: int, kg: int) -> torch.Tensor:
    shifts = torch.arange(0, 32, 4, device=qz.device, dtype=torch.int32)
    res = (qz.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF
    return res.reshape(kg, n).t().to(torch.int8)


def main() -> int:
    key = "model.layers.1.block_sparse_moe.experts.0.w1.weight"
    w = fetch(key).to(torch.float32)
    print(f"{key} shape={tuple(w.shape)}")

    group = 64
    q, scale, zero = quantize_asym(w, group)
    qw = pack_qweight(q)
    print(
        f"packed qweight {tuple(qw.shape)} {qw.dtype} | scales {tuple(scale.shape)} "
        f"| qzeros {tuple(zero.shape)}"
    )

    qz = pack_qzeros(zero)
    print(f"packed qzeros {tuple(qz.shape)} {qz.dtype}")
    zp_rt = unpack_qzeros(qz, *zero.shape)
    z_ok = bool((zp_rt == zero).all())
    print(f"qzeros pack/unpack lossless: {z_ok}")

    q_rt = unpack_qweight(qw, *w.shape)
    rt_ok = bool((q_rt == q).all())
    print(f"pack/unpack lossless: {rt_ok}")

    w_hat = dequantize(q_rt, scale, zp_rt, group).to(w.dtype)
    rel = ((w_hat - w).norm() / w.norm()).item()
    print(f"roundtrip relative Frobenius error (W4A16 g{group} asym): {rel:.3%}")

    # 体积估算：280B 参数，权重 4bit + scale/zp(fp16，每 group 64 一个)
    n_params = 280e9
    bits = 4 + 2 * 16 / group
    est_gb = n_params * bits / 8 / 2**30
    print(f"estimated full-model size: {est_gb:.1f} GiB (4bit + g{group} scales/zeros fp16)")

    ok = rt_ok and z_ok and 0.08 < rel < 0.12
    print(f"RESULT -> {'PASS' if ok else 'FAIL'} (期望 rel ≈ 10%，与 wp3_quant_probe 一致)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
