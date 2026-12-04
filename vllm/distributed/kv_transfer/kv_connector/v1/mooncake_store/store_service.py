# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
from collections.abc import Callable
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import ReqMeta
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.host_staging import (
    HostStagingPool,
    split_by_capacity,
)
from vllm.logger import init_logger

logger = init_logger(__name__)


class MooncakeStoreService:
    """Own cache I/O queues; transfer threads retain CUDA buffer ownership."""

    def __init__(self, store: Any, host_staging: HostStagingPool | None = None) -> None:
        self.store = store
        self.host_staging = host_staging
        self.save_queue: queue.Queue[ReqMeta | None] = queue.Queue()
        self.load_queue: queue.Queue[ReqMeta] = queue.Queue()

    @staticmethod
    def _validate_results(results: list[int], count: int) -> bool:
        if len(results) == count:
            return True
        logger.warning("Mooncake returned %d results for %d keys", len(results), count)
        return False

    def check_save_exists(self, keys: list[str]) -> list[int]:
        results = self.store.batch_is_exist(keys)
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config: Any,
    ) -> list[int]:
        results: list[int] = []
        if self.host_staging is None:
            results = self.store.batch_put_from_multi_buffers(
                keys, addrs, sizes, replicate_config
            )
        else:
            # Stage each chunk through pinned host memory; a chunk is bounded
            # by the pool capacity so the copy plan stays within the buffer.
            capacity = self.host_staging.capacity_bytes
            # The dummy client maps only its own mem pool, and multi-buffer
            # batches over unrelated mem-pool slices come back with
            # per-key negative codes. Submit one key per call so every staged
            # slice is addressed on its own.
            for start, end in split_by_capacity(sizes, capacity):
                # Stage and submit one key at a time: the dummy client is only
                # reliable when a call addresses a single staged window, so
                # every key reuses offset 0 instead of spanning the buffer.
                for key, key_addrs, key_sizes in zip(
                    keys[start:end], addrs[start:end], sizes[start:end], strict=True
                ):
                    host_addrs = self.host_staging.stage_out([key_addrs], [key_sizes])
                    results.extend(
                        self.store.batch_put_from_multi_buffers(
                            [key], host_addrs, [key_sizes], replicate_config
                        )
                    )
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def get(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        results: list[int] = []
        if self.host_staging is None:
            results = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
        else:
            capacity = self.host_staging.capacity_bytes
            for start, end in split_by_capacity(sizes, capacity):
                chunk: list[int] = []
                for key, key_addrs, key_sizes in zip(
                    keys[start:end], addrs[start:end], sizes[start:end], strict=True
                ):
                    host_addrs, copies = self.host_staging.stage_in(
                        [key_addrs], [key_sizes]
                    )
                    value = self.store.batch_get_into_multi_buffers(
                        [key], host_addrs, [key_sizes]
                    )
                    chunk.extend(value)
                    if value and value[0] >= 0:
                        self.host_staging.commit_in(copies)
                results.extend(chunk)
        return (
            results if self._validate_results(results, len(keys)) else [-1] * len(keys)
        )

    def lookup_exists(
        self, keys: list[str], exists_fn: Callable[[list[str]], list[int]]
    ) -> list[int]:
        results = exists_fn(keys)
        if not self._validate_results(results, len(keys)):
            results = [-1] * len(keys)
        return results
