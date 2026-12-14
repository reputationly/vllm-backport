# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
import threading
import time
from collections.abc import Callable
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import ReqMeta
from vllm.logger import init_logger

logger = init_logger(__name__)

MOONCAKE_INVALID_PARAMS = -600
MOONCAKE_TRANSFER_FAIL = -800
INVALID_BATCHES_BEFORE_REBUILD = 3
MIN_REBUILD_INTERVAL_S = 300.0


class MooncakeStoreService:
    """Own cache I/O queues; transfer threads retain CUDA buffer ownership."""

    def __init__(
        self,
        store: Any,
        rebuild_store: Callable[[], Any] | None = None,
    ) -> None:
        self.store = store
        self.rebuild_store = rebuild_store
        self.save_queue: queue.Queue[ReqMeta | None] = queue.Queue()
        self.load_queue: queue.Queue[ReqMeta] = queue.Queue()
        self.num_rebuilds = 0
        self.num_put_retries = 0
        self.num_put_retry_recovered = 0
        self._retired_store: Any | None = None
        self._invalid_batch_count = 0
        self._invalid_batch_lock = threading.Lock()
        self._rebuild_lock = threading.Lock()
        self._last_rebuild = -float("inf")

    @staticmethod
    def _validate_results(results: list[int], count: int) -> bool:
        if len(results) == count:
            return True
        logger.warning("Mooncake returned %d results for %d keys", len(results), count)
        return False

    def _note_batch_results(self, results: list[int]) -> None:
        if self.rebuild_store is None or not results:
            return
        should_rebuild = False
        with self._invalid_batch_lock:
            if any(result >= 0 for result in results):
                self._invalid_batch_count = 0
            elif all(result == MOONCAKE_INVALID_PARAMS for result in results):
                self._invalid_batch_count += 1
                should_rebuild = (
                    self._invalid_batch_count >= INVALID_BATCHES_BEFORE_REBUILD
                )
        if should_rebuild:
            self._maybe_rebuild()

    @staticmethod
    def _close_store(store: Any, description: str) -> None:
        try:
            store.close()
        except Exception as e:
            logger.warning(
                "Error closing %s MooncakeDistributedStore: %s", description, e
            )

    def _maybe_rebuild(self) -> None:
        if self.rebuild_store is None:
            return
        if not self._rebuild_lock.acquire(blocking=False):
            return
        try:
            with self._invalid_batch_lock:
                if self._invalid_batch_count < INVALID_BATCHES_BEFORE_REBUILD:
                    return
            now = time.monotonic()
            if now - self._last_rebuild < MIN_REBUILD_INTERVAL_S:
                return
            try:
                new_store = self.rebuild_store()
            except Exception as e:
                self._last_rebuild = now
                logger.error("Mooncake dummy-client store rebuild failed: %s", e)
                return

            if self._retired_store is not None:
                retired = self._retired_store
                self._retired_store = None
                self._close_store(retired, "previously retired")
            old_store = self.store
            self._retired_store = old_store
            self.store = new_store
            with self._invalid_batch_lock:
                self._invalid_batch_count = 0
            self._last_rebuild = now
            self.num_rebuilds += 1
            logger.warning(
                "Rebuilt Mooncake dummy-client store after %d consecutive "
                "INVALID_PARAMS batches; the node-local client had likely "
                "expired this dummy client",
                INVALID_BATCHES_BEFORE_REBUILD,
            )
        finally:
            self._rebuild_lock.release()

    def close_retired(self) -> None:
        retired = self._retired_store
        if retired is None:
            return
        self._retired_store = None
        self._close_store(retired, "retired")

    def check_save_exists(self, keys: list[str]) -> list[int]:
        store = self.store
        results = store.batch_is_exist(keys)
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
        store = self.store
        results = list(
            store.batch_put_from_multi_buffers(keys, addrs, sizes, replicate_config)
        )
        if not self._validate_results(results, len(keys)):
            return [-1] * len(keys)

        retry_indices = [
            index
            for index, result in enumerate(results)
            if result == MOONCAKE_TRANSFER_FAIL
        ]
        if retry_indices and not getattr(replicate_config, "group_ids", None):
            retry_keys = [keys[index] for index in retry_indices]
            retry_addrs = [addrs[index] for index in retry_indices]
            retry_sizes = [sizes[index] for index in retry_indices]
            self.num_put_retries += len(retry_indices)
            retry_results = list(
                store.batch_put_from_multi_buffers(
                    retry_keys, retry_addrs, retry_sizes, replicate_config
                )
            )
            if self._validate_results(retry_results, len(retry_indices)):
                for index, retry_result in zip(retry_indices, retry_results):
                    results[index] = retry_result
                    if retry_result >= 0:
                        self.num_put_retry_recovered += 1

        self._note_batch_results(results)
        return results

    def get(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        store = self.store
        results = list(store.batch_get_into_multi_buffers(keys, addrs, sizes))
        if not self._validate_results(results, len(keys)):
            return [-1] * len(keys)
        self._note_batch_results(results)
        return results

    def lookup_exists(
        self, keys: list[str], exists_fn: Callable[[list[str]], list[int]]
    ) -> list[int]:
        results = exists_fn(keys)
        if not self._validate_results(results, len(keys)):
            results = [-1] * len(keys)
        return results
