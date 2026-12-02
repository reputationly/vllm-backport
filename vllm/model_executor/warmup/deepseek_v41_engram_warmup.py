# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm up the DeepSeek-V4.1 Engram host-lookup kernel before serving.

`_engram_lookup_kernel` is Triton-JIT'ed on first use, and its `BLOCK_R`
tile is a constexpr of the row count, so the first request of a given batch
shape paid the compile cost inside inference. Run one lookup per table at
startup so the small-batch specialization is compiled before any request.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def deepseek_v41_engram_lookup_warmup(worker: Worker) -> None:
    """Compile the Engram lookup kernel for each of this rank's tables."""
    if "vllm.models.deepseek_v41" not in sys.modules:
        return
    from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding

    tables = [
        module
        for module in worker.get_model().modules()
        if isinstance(module, ParallelEngramEmbedding)
    ]
    if not tables:
        return

    device = worker.device
    for table in tables:
        # `lookup` reads its ids as [tokens, n_hash_cols] indexed by global
        # head, so the warmup row spans the full width; `out` is head-sharded.
        indices = torch.zeros((1, table.n_hash_cols), dtype=torch.int32, device=device)
        out = torch.empty(
            (1, table.part_n_hash_cols, table.dim),
            dtype=torch.bfloat16,
            device=device,
        )
        table.lookup(indices, out)

    logger.info_once(
        "Warmed up the DeepSeek-V4.1 Engram lookup kernel for %d table(s).",
        len(tables),
    )
