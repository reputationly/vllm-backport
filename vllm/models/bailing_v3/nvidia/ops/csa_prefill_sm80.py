# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fast Ling CSA indexer prefill for SM80.

The SM90 path uses DeepGEMM's fused MQA logits kernel.  On SM80 the generic
fallback computes one FP32 einsum per row and argsorts up to 250K blocks for
1M-token prompts.  Borrow the Triton score kernel shape from QSA and vLLM's
``top_k_per_row_prefill`` (the DSv4.1 SM80 path): both inputs are dequantized
E4M3 values in BF16, the dot product accumulates in FP32, and the head gates
and key scales are applied inside the score kernel before the bounded top-k.
"""

from typing import Any

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.models.bailing_v3.nvidia.ops.csa import csa_dense_indices, gather_csa_keys
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up

_TILE_R = 8
_BLOCK_N = 64
_K_TILES = 16


def _row_shard(rows: int, tp_group: Any) -> tuple[int, int, list[int]] | None:
    if tp_group is None:
        return None
    world_size = tp_group.world_size
    if world_size <= 1 or rows < world_size:
        return None
    bounds = [rank * rows // world_size for rank in range(world_size + 1)]
    sizes = [bounds[rank + 1] - bounds[rank] for rank in range(world_size)]
    rank = tp_group.rank_in_group
    return bounds[rank], bounds[rank + 1], sizes


@triton.jit(do_not_specialize=["num_rows"])
def _csa_mqa_prefill_kernel(
    query,
    keys,
    key_scales,
    weights,
    visible_blocks,
    logits,
    query_s0,
    query_s1,
    key_s0,
    weight_s0,
    weight_s1,
    logit_s0,
    num_rows,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
):
    heads_padded: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    block_d: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    row_tile = tl.program_id(0)
    row_start = row_tile * TILE_R
    if row_start >= num_rows:
        return
    rows = row_start + tl.arange(0, TILE_R)
    valid_rows = rows < num_rows
    visible = tl.load(visible_blocks + rows, valid_rows, other=0)
    max_visible = tl.max(visible, axis=0)
    k_tile_start = tl.program_id(1) * K_TILES
    if k_tile_start * BLOCK_N >= max_visible:
        return
    k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))

    dims = tl.arange(0, block_d)
    m = tl.arange(0, TILE_R * heads_padded)
    row_m = m // heads_padded
    head_m = m % heads_padded
    q_rows = row_start + row_m
    head_mask = (head_m < NUM_HEADS) & (q_rows < num_rows)
    query_tile = tl.load(
        query
        + q_rows[None, :] * query_s0
        + (head_m * query_s1)[None, :]
        + dims[:, None],
        mask=(q_rows[None, :] < num_rows)
        & (head_m[None, :] < NUM_HEADS)
        & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    # The head gate is per (query row, head), including the query scale.
    w = tl.load(
        weights + q_rows * weight_s0 + head_m * weight_s1,
        mask=head_mask,
        other=0.0,
    )
    w = tl.reshape(w, (TILE_R, heads_padded))
    columns = tl.arange(0, BLOCK_N)
    for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
        cols = tile * BLOCK_N + columns
        live = cols < max_visible
        key_tile = tl.load(
            keys + cols[:, None] * key_s0 + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        scores = tl.dot(key_tile, query_tile, out_dtype=tl.float32)
        scores = tl.reshape(scores, (BLOCK_N, TILE_R, heads_padded))
        score = tl.sum(tl.maximum(scores, 0.0) * w[None, :, :], axis=2)
        score *= tl.load(key_scales + cols, live, other=0.0)[:, None]
        tl.store(
            logits + rows[None, :] * logit_s0 + cols[:, None],
            score,
            mask=valid_rows[None, :] & (cols[:, None] < visible[None, :]),
        )


def _select_prefill_blocks_sm80(
    query: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    key_scales: torch.Tensor,
    complete: torch.Tensor,
    width: int,
    rows_per_chunk: int,
    topk: int,
) -> torch.Tensor:
    rows, heads, dim = query.shape
    device = query.device
    zeros = torch.zeros(rows_per_chunk, device=device, dtype=torch.int32)
    selected = torch.empty((rows, topk), device=device, dtype=torch.int32)
    for lo in range(0, rows, rows_per_chunk):
        hi = min(lo + rows_per_chunk, rows)
        n = hi - lo
        logits = torch.empty((n, width), device=device, dtype=torch.float32)
        grid = (triton.cdiv(n, _TILE_R), triton.cdiv(width, _BLOCK_N * _K_TILES))
        _csa_mqa_prefill_kernel[grid](
            query[lo:hi],
            keys,
            key_scales,
            weights[lo:hi],
            complete[lo:hi],
            logits,
            query.stride(0),
            query.stride(1),
            keys.stride(0),
            weights.stride(0),
            weights.stride(1),
            logits.stride(0),
            n,
            NUM_HEADS=heads,
            HEAD_DIM=dim,
            TILE_R=_TILE_R,
            BLOCK_N=_BLOCK_N,
            K_TILES=_K_TILES,
            STAGES=2,
            num_warps=4,
        )
        ops.top_k_per_row_prefill(
            logits,
            zeros[:n],
            complete[lo:hi],
            selected[lo:hi],
            n,
            logits.stride(0),
            logits.stride(1),
            topk,
        )
    return selected.sort(dim=-1).values


def _write_prefill_indices(
    out: torch.Tensor,
    selected: torch.Tensor,
    visible: torch.Tensor,
    complete: torch.Tensor,
    ratio: int,
    topk: int,
    token_width: int,
    rows_per_chunk: int,
) -> None:
    device = out.device
    rows = selected.shape[0]
    members = torch.arange(ratio, device=device, dtype=torch.int32)
    offsets = torch.arange(ratio - 1, device=device, dtype=torch.int32)
    for lo in range(0, rows, rows_per_chunk):
        hi = min(lo + rows_per_chunk, rows)
        selected_chunk = selected[lo:hi]
        visible_chunk = visible[lo:hi]
        complete_chunk = complete[lo:hi]
        tokens = (selected_chunk[:, :, None] * ratio + members).flatten(1)
        tail = complete_chunk[:, None] * ratio + offsets
        tail = tail.masked_fill(offsets[None, :] >= visible_chunk[:, None] % ratio, -1)
        dense = csa_dense_indices(visible_chunk, token_width)
        expanded = torch.cat((tokens, tail), dim=1)
        out[lo:hi, :token_width].copy_(
            torch.where((complete_chunk <= topk)[:, None], dense, expanded).int()
        )


def csa_prefill_indices_sm80(
    query: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    page_size: int,
    prefix: int,
    ratio: int,
    budget: int,
    out: torch.Tensor,
    tp_group: Any = None,
) -> None:
    """Fill ``out`` with Ling CSA token indices for one request's prefill chunk.

    ``query`` is E4M3-quantized (after the Hadamard rotation), ``weights``
    already carries the query scale and head gate.  The compressed key cache
    is E4M3 + per-block FP32 scale.  All semantics match ``csa_select_tokens``.
    """
    rows, heads, dim = query.shape
    device = query.device
    if rows == 0:
        return
    visible = torch.arange(
        prefix + 1, prefix + rows + 1, device=device, dtype=torch.int32
    )
    complete = visible // ratio
    token_width = budget + ratio - 1
    if (prefix + rows) // ratio <= budget // ratio:
        out[:, :token_width].copy_(csa_dense_indices(visible, token_width))
        return

    blocks = (prefix + rows) // ratio
    keys, key_scales = gather_csa_keys(cache, block_table, page_size, blocks, dim)
    width = round_up(blocks, 64)
    max_logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    rows_per_chunk = max(1, max_logits_bytes // (width * 4))
    topk = budget // ratio
    shard = _row_shard(rows, tp_group)
    if shard is None:
        row_start, row_end = 0, rows
    else:
        row_start, row_end, sizes = shard

    # E4M3 values are exactly representable in BF16 and Triton on SM80 cannot
    # even form the fp8e4nv type, so decode once through CUDA's cast.
    query_bf16 = query[row_start:row_end].to(torch.bfloat16).contiguous()
    weights = weights[row_start:row_end].contiguous()
    keys_bf16 = keys.to(torch.bfloat16).contiguous()
    key_scales = key_scales.contiguous()
    selected = _select_prefill_blocks_sm80(
        query_bf16,
        weights,
        keys_bf16,
        key_scales,
        complete[row_start:row_end],
        width,
        rows_per_chunk,
        topk,
    )
    if shard is not None:
        selected = tp_group.all_gatherv(selected, dim=0, sizes=sizes)
    _write_prefill_indices(
        out, selected, visible, complete, ratio, topk, token_width, rows_per_chunk
    )
