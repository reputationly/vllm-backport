# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80-compatible NVFP4 DeepSeek MLA KV-cache writer.

The 352-byte token record is the generic DeepSeek V3.2 ``nvfp4_ds_mla``
layout: 256 bytes of packed E2M1 NoPE latent, 64 bytes of unscaled E4M3
RoPE, and 32 permuted E4M3 group scales (one per 16 NoPE values).
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.common import e4m3_uint8_to_f32, f32_to_e4m3_uint8

_NVFP4_DS_MLA_ROW_BYTES = 352
_NVFP4_MIN_SCALE = 2.0**-9
_NVFP4_MAX_SCALE = 448.0


@triton.jit
def _nvfp4_e2m1_quantize(x):
    """FP32 to E2M1 nibble, nearest-even and saturating."""
    a = tl.abs(x)
    code = tl.where(a > 0.25, 1, 0)
    code += tl.where(a >= 0.75, 1, 0)
    code += tl.where(a > 1.25, 1, 0)
    code += tl.where(a >= 1.75, 1, 0)
    code += tl.where(a > 2.5, 1, 0)
    code += tl.where(a >= 3.5, 1, 0)
    code += tl.where(a > 5.0, 1, 0)
    sign = tl.where(x < 0.0, 8, 0)
    return (code + sign).to(tl.uint32)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "stride_kv_row",
        "block_stride_rows",
    ]
)
def _triton_mla_nvfp4_store_kernel(
    kv_c_ptr,
    k_pe_ptr,
    kv_cache_ptr,
    slot_ptr,
    num_tokens,
    stride_kc_tok,
    stride_kp_tok,
    stride_kv_row,
    block_stride_rows,
    BLOCK_SIZE: tl.constexpr,
    KV_LORA_RANK: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_ptr + token).to(tl.int64)
    valid = slot >= 0
    block = slot // BLOCK_SIZE
    offset = slot % BLOCK_SIZE
    dst_row = block * block_stride_rows + offset
    dst = kv_cache_ptr + dst_row * stride_kv_row

    # 32 groups of 16 NoPE values.
    g = tl.arange(0, KV_LORA_RANK // 16)[:, None]
    i = tl.arange(0, 16)[None, :]
    offs = g * 16 + i
    x = tl.load(kv_c_ptr + token * stride_kc_tok + offs).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 0.001953125), 448.0)
    scale_code = f32_to_e4m3_uint8(scale)
    scale_val = e4m3_uint8_to_f32(scale_code)
    q = x / scale_val[:, None]
    code = _nvfp4_e2m1_quantize(q)

    # Pack two nibbles per byte (low nibble = even element).
    code2 = tl.reshape(code, (KV_LORA_RANK // 2, 2))
    even, odd = tl.split(code2)
    packed = (even | (odd << 4)).to(tl.uint8)
    tl.store(dst + tl.arange(0, KV_LORA_RANK // 2), packed, mask=valid)

    # 32 E4M3 group scales, stored in the 8x4 -> 4x8 permuted layout.
    s = tl.arange(0, KV_LORA_RANK // 16)
    scale_pos = 8 * (s & 3) + (s >> 2)
    tl.store(dst + 320 + scale_pos, scale_code, mask=valid)

    # 64 unscaled E4M3 RoPE values.
    r = tl.arange(0, ROPE_DIM)
    k_pe = tl.load(k_pe_ptr + token * stride_kp_tok + r).to(tl.float32)
    tl.store(dst + 256 + r, f32_to_e4m3_uint8(k_pe), mask=valid)


def triton_mla_nvfp4_store(
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    kv_rows: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    block_stride_rows: int,
) -> None:
    """Write BF16 latent/RoPE rows into a 352-byte NVFP4 KV cache."""
    assert kv_c_normed.ndim == 2 and kv_c_normed.shape[1] == 512
    assert k_pe.ndim == 2 and k_pe.shape[1] == 64
    assert kv_rows.ndim == 2 and kv_rows.shape[1] == _NVFP4_DS_MLA_ROW_BYTES
    assert kv_rows.dtype == torch.uint8
    num_tokens = kv_c_normed.shape[0]
    if num_tokens == 0:
        return
    assert slot_mapping.numel() == num_tokens
    kv_c_normed = kv_c_normed.contiguous()
    k_pe = k_pe.contiguous()
    slot_mapping = slot_mapping.reshape(-1).to(torch.int64)
    _triton_mla_nvfp4_store_kernel[(num_tokens,)](
        kv_c_normed,
        k_pe,
        kv_rows,
        slot_mapping,
        num_tokens,
        kv_c_normed.stride(0),
        k_pe.stride(0),
        kv_rows.stride(0),
        block_stride_rows,
        BLOCK_SIZE=block_size,
        KV_LORA_RANK=512,
        ROPE_DIM=64,
        num_warps=4,
        num_stages=1,
    )
