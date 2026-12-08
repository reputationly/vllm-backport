# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the Triton sparse MLA kernel.

Compares split-KV against the single-pass (`num_kv_splits=1`) path
produced by the same kernel — both paths must agree to within bf16 ULPs.
"""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.triton_mla_sparse_kernel import (
    _BLOCK_DV,
    _DIM_QK,
    triton_mla_sparse_attention,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Triton sparse MLA kernel requires CUDA/ROCm",
)


@pytest.fixture(scope="module")
def kv_cache():
    torch.manual_seed(0)
    return torch.randn(32768, 1, _DIM_QK, dtype=torch.bfloat16, device="cuda")


def _assert_split_matches_single_pass(
    num_tokens: int,
    num_heads: int,
    topk: int,
    num_kv_splits: int | None,
    kv_cache: torch.Tensor,
) -> None:
    torch.manual_seed(0)
    q = torch.randn(num_tokens, num_heads, _DIM_QK, dtype=torch.bfloat16, device="cuda")
    indices = torch.randint(
        0, kv_cache.shape[0], (num_tokens, 1, topk), dtype=torch.int32, device="cuda"
    )
    out_ref = triton_mla_sparse_attention(
        q,
        kv_cache,
        indices,
        sm_scale=0.1,
        num_kv_splits=1,
    )
    out = triton_mla_sparse_attention(
        q,
        kv_cache,
        indices,
        sm_scale=0.1,
        num_kv_splits=num_kv_splits,
    )
    torch.testing.assert_close(
        out.float(),
        out_ref.float(),
        atol=5e-2,
        rtol=5e-3,
    )


@pytest.mark.parametrize(
    "num_tokens,num_heads",
    [(1, 16), (1, 128), (8, 32), (32, 128), (128, 16)],
)
@pytest.mark.parametrize("topk", [1024, 2048, 4096])
@pytest.mark.parametrize("num_kv_splits", [2, 4, 8])
def test_split_kv_matches_single_pass(
    num_tokens, num_heads, topk, num_kv_splits, kv_cache
):
    _assert_split_matches_single_pass(
        num_tokens,
        num_heads,
        topk,
        num_kv_splits,
        kv_cache,
    )


@pytest.mark.parametrize("num_tokens", [1, 8, 32, 128])
def test_auto_split_matches_single_pass(num_tokens, kv_cache):
    _assert_split_matches_single_pass(
        num_tokens,
        num_heads=128,
        topk=2048,
        num_kv_splits=None,
        kv_cache=kv_cache,
    )


@pytest.mark.parametrize("num_kv_splits", [1, 2, 4, 8])
def test_short_prefill_no_nan(num_kv_splits, kv_cache):
    """Regression: short prefill where most topk slots are -1 sentinels.

    The indexer fills 2048 topk positions with only a handful of valid
    indices; the rest are -1. Before the NEG_LARGE sentinel fix, the online
    softmax produced NaN via `max(-inf, -inf) = -inf` and
    `exp2(-inf − -inf) = NaN`, poisoning every split.
    """
    torch.manual_seed(0)
    num_tokens, num_heads, topk = 5, 16, 2048
    q = torch.randn(num_tokens, num_heads, _DIM_QK, dtype=torch.bfloat16, device="cuda")
    indices = torch.full((num_tokens, 1, topk), -1, dtype=torch.int32, device="cuda")
    # Only the first `t+1` slots of each query hold valid indices; the
    # remaining ~2045 slots are -1, producing many all-invalid BLOCK_N tiles.
    for t in range(num_tokens):
        indices[t, 0, : t + 1] = torch.arange(
            64, 64 + t + 1, dtype=torch.int32, device="cuda"
        )
    out = triton_mla_sparse_attention(
        q, kv_cache, indices, sm_scale=0.0417, num_kv_splits=num_kv_splits
    )
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


def _reference_sparse_mla(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """fp32 torch reference: sink joins the softmax denominator.

    The kernel uses each KV row as both K and V (V = the first `_BLOCK_DV`
    lanes), so the reference does the same. Indices of -1 are padding.
    """
    num_tokens, num_heads, dim_qk = q.shape
    qf = q.float()
    kf = kv[:, 0, :].float()
    vf = kf[:, :_BLOCK_DV]
    out = torch.zeros(num_tokens, num_heads, _BLOCK_DV, device=q.device)
    for t in range(num_tokens):
        idx = indices[t, 0]
        valid = idx >= 0
        if not valid.any():
            # Sink-only rows contribute no value mass -> zero output.
            continue
        sel = idx[valid].long()
        k = kf[sel]  # [n, dim_qk]
        scores = (qf[t] @ k.T) * sm_scale  # [num_heads, n]
        weights = torch.exp(scores - scores.max(dim=-1, keepdim=True).values)
        denom = weights.sum(dim=-1)
        if sinks is not None:
            denom = denom + torch.exp(sinks.float() - scores.max(dim=-1).values)
        out[t] = (weights @ vf[sel]) / denom.unsqueeze(-1)
    return out


def _make_inputs(num_tokens: int, num_heads: int, topk: int, kv_cache, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(
        num_tokens, num_heads, _DIM_QK, dtype=torch.bfloat16, device="cuda"
    )
    seq = kv_cache.shape[0]
    indices = torch.randint(
        0, seq, (num_tokens, 1, topk), dtype=torch.int32, device="cuda"
    )
    return q, indices


@pytest.mark.parametrize("num_kv_splits", [1, 2, 4, 8])
@pytest.mark.parametrize("num_heads", [16, 64])
def test_sink_matches_reference(num_kv_splits, num_heads, kv_cache):
    """Sinks must match the fp32 reference on both kernel paths."""
    q, indices = _make_inputs(7, num_heads, 2048, kv_cache)
    sinks = torch.randn(num_heads, dtype=torch.float32, device="cuda") * 2.0
    out = triton_mla_sparse_attention(
        q, kv_cache, indices, sm_scale=0.0417, num_kv_splits=num_kv_splits,
        sinks=sinks,
    )
    ref = _reference_sparse_mla(q, kv_cache, indices, 0.0417, sinks)
    err = (out.float() - ref).abs()
    assert err.max().item() <= 2e-2, f"max abs {err.max().item():.4f}"
    assert err.mean().item() <= 2e-3, f"mean abs {err.mean().item():.5f}"


@pytest.mark.parametrize("num_kv_splits", [1, 4])
def test_no_sink_matches_reference(num_kv_splits, kv_cache):
    q, indices = _make_inputs(7, 64, 2048, kv_cache, seed=1)
    out = triton_mla_sparse_attention(
        q, kv_cache, indices, sm_scale=0.0417, num_kv_splits=num_kv_splits
    )
    ref = _reference_sparse_mla(q, kv_cache, indices, 0.0417, None)
    err = (out.float() - ref).abs()
    assert err.max().item() <= 2e-2
    assert err.mean().item() <= 2e-3


@pytest.mark.parametrize("num_kv_splits", [1, 4])
def test_sink_neg_inf_is_bitwise_identical(num_kv_splits, kv_cache):
    """`sinks = -inf` must reproduce the sink-free output exactly."""
    q, indices = _make_inputs(7, 64, 2048, kv_cache, seed=2)
    base = triton_mla_sparse_attention(
        q, kv_cache, indices, sm_scale=0.0417, num_kv_splits=num_kv_splits
    )
    sinks = torch.full((64,), float("-inf"), dtype=torch.float32, device="cuda")
    with_sink = triton_mla_sparse_attention(
        q, kv_cache, indices, sm_scale=0.0417, num_kv_splits=num_kv_splits,
        sinks=sinks,
    )
    assert torch.equal(base, with_sink)


@pytest.mark.parametrize("num_kv_splits", [1, 2, 8])
def test_empty_rows_with_finite_sink_are_zero(num_kv_splits, kv_cache):
    """Rows with only -1 padding must be 0 (not NaN) when a sink is present.

    Note the two paths differ internally: the single-pass kernel accumulates
    `e_sum = number of masked lanes`, while the split path merges to
    `e_sum = 0`. Both must produce 0.
    """
    num_tokens, num_heads, topk = 5, 16, 2048
    torch.manual_seed(0)
    q = torch.randn(
        num_tokens, num_heads, _DIM_QK, dtype=torch.bfloat16, device="cuda"
    )
    indices = torch.full((num_tokens, 1, topk), -1, dtype=torch.int32, device="cuda")
    for t in range(num_tokens):
        indices[t, 0, : t + 1] = torch.arange(64, 64 + t + 1, dtype=torch.int32)
    # row 0 has a valid index; rows 1..4 have only padding for the first slice
    indices[1:, 0, :] = -1
    sinks = torch.randn(num_heads, dtype=torch.float32, device="cuda")
    out = triton_mla_sparse_attention(
        q, kv_cache, indices, sm_scale=0.0417, num_kv_splits=num_kv_splits,
        sinks=sinks,
    )
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()
    assert torch.all(out[1:] == 0)


def test_large_sink_drives_output_to_zero(kv_cache):
    q, indices = _make_inputs(7, 64, 2048, kv_cache, seed=3)
    big = torch.full((64,), 20.0, dtype=torch.float32, device="cuda")
    out = triton_mla_sparse_attention(
        q, kv_cache, indices, sm_scale=0.0417, num_kv_splits=1, sinks=big
    )
    assert out.abs().max().item() <= 5e-3
