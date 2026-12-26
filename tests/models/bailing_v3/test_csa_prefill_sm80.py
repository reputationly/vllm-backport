# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm.envs as envs
from vllm.models.bailing_v3.nvidia.ops.csa import (
    csa_block_scores,
    csa_select_tokens,
    gather_csa_keys,
)
from vllm.models.bailing_v3.nvidia.ops.csa_prefill_sm80 import (
    csa_prefill_indices_sm80,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA Triton")
@pytest.mark.parametrize(
    ("prefix", "rows"),
    [(0, 8), (2047, 8), (4000, 32), (5000, 64)],
)
def test_csa_sm80_prefill_matches_fallback(prefix: int, rows: int):
    torch.manual_seed(123)
    head_dim, heads, ratio, budget, page_size = 128, 32, 4, 2048, 4
    blocks = 1300
    pages = (blocks + page_size - 1) // page_size
    cache = torch.zeros(
        pages, page_size, 1, head_dim + 4, dtype=torch.uint8, device="cuda"
    )
    values = torch.randn(blocks, head_dim, device="cuda").clamp(-3, 3)
    cache.view(-1, head_dim + 4)[:blocks, :head_dim] = values.to(
        torch.float8_e4m3fn
    ).view(torch.uint8)
    scales = torch.rand(blocks, device="cuda") + 0.1
    cache.view(-1, head_dim + 4)[:blocks, head_dim : head_dim + 4] = scales.view(
        torch.uint8
    ).view(blocks, 4)
    table = torch.arange(pages, dtype=torch.int32, device="cuda")

    query = torch.randn(rows, heads, head_dim, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(rows, heads, device="cuda")
    total_blocks = (prefix + rows) // ratio
    keys, key_scales = gather_csa_keys(cache, table, page_size, total_blocks, head_dim)
    visible = torch.arange(
        prefix + 1, prefix + rows + 1, device="cuda", dtype=torch.int32
    )
    expected = csa_select_tokens(
        csa_block_scores(query, keys, weights) * key_scales,
        visible,
        ratio,
        budget,
    )

    out = torch.full((rows, 2176), -1, dtype=torch.int32, device="cuda")
    csa_prefill_indices_sm80(
        query,
        weights,
        cache,
        table,
        page_size,
        prefix,
        ratio,
        budget,
        out,
    )

    assert torch.equal(out[:, : expected.shape[1]], expected)
    assert (out[:, expected.shape[1] :] == -1).all()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA Triton")
def test_csa_sm80_prefill_chunks_with_1mb_logits_budget(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 1)
    torch.manual_seed(321)
    head_dim, heads, ratio, budget, page_size = 128, 32, 4, 2048, 4
    prefix, rows = 100000, 16
    blocks = (prefix + rows) // ratio
    width = (blocks + 63) // 64 * 64
    assert 1024 * 1024 // (width * 4) < rows
    pages = (blocks + page_size - 1) // page_size
    cache = torch.zeros(
        pages, page_size, 1, head_dim + 4, dtype=torch.uint8, device="cuda"
    )
    values = torch.randn(blocks, head_dim, device="cuda").clamp(-3, 3)
    cache.view(-1, head_dim + 4)[:blocks, :head_dim] = values.to(
        torch.float8_e4m3fn
    ).view(torch.uint8)
    scales = torch.rand(blocks, device="cuda") + 0.1
    cache.view(-1, head_dim + 4)[:blocks, head_dim : head_dim + 4] = scales.view(
        torch.uint8
    ).view(blocks, 4)
    table = torch.arange(pages, dtype=torch.int32, device="cuda")
    query = torch.randn(rows, heads, head_dim, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(rows, heads, device="cuda")
    keys, key_scales = gather_csa_keys(cache, table, page_size, blocks, head_dim)
    visible = torch.arange(
        prefix + 1, prefix + rows + 1, device="cuda", dtype=torch.int32
    )
    expected = csa_select_tokens(
        csa_block_scores(query, keys, weights) * key_scales,
        visible,
        ratio,
        budget,
    )
    out = torch.full((rows, 2176), -1, dtype=torch.int32, device="cuda")
    csa_prefill_indices_sm80(
        query,
        weights,
        cache,
        table,
        page_size,
        prefix,
        ratio,
        budget,
        out,
    )
    assert torch.equal(out[:, : expected.shape[1]], expected)
    assert (out[:, expected.shape[1] :] == -1).all()
