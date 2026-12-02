# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the Mooncake host-staging transfer path."""

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.host_staging import (
    parse_size,
    split_by_capacity,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (
    MooncakeStoreService,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("131072", 131072),
        ("512KB", 512 * 1024),
        ("512KiB", 512 * 1024),
        ("1GB", 1024**3),
        ("1gib", 1024**3),
        (2048, 2048),
    ],
)
def test_parse_size(raw, expected):
    assert parse_size(raw) == expected


def test_parse_size_rejects_unknown_unit():
    with pytest.raises(ValueError, match="Unknown size unit"):
        parse_size("1XB")


def test_split_by_capacity_keeps_keys_whole():
    assert split_by_capacity([[10], [10], [10]], 25) == [(0, 2), (2, 3)]


def test_split_by_capacity_single_key_too_large():
    with pytest.raises(ValueError, match="exceeds staging capacity"):
        split_by_capacity([[30]], 20)


class _FakeStore:
    def __init__(self):
        self.put_calls: list[tuple[list[str], list[list[int]]]] = []
        self.get_calls: list[tuple[list[str], list[list[int]]]] = []

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, config):
        self.put_calls.append((list(keys), [list(a) for a in addrs]))
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        self.get_calls.append((list(keys), [list(a) for a in addrs]))
        return [1] * len(keys)

    def batch_is_exist(self, keys):
        return [0] * len(keys)


class _FakePool:
    """Stand-in for HostStagingPool: offsets device addrs by 1000."""

    capacity_bytes = 20

    def __init__(self):
        self.committed: list[tuple[int, int, int]] = []

    def stage_out(self, addrs, sizes):
        return [[addr[0] + 1000] for addr in addrs]

    def stage_in(self, addrs, sizes):
        host_addrs = [[addr[0] + 1000] for addr in addrs]
        copies = [
            (addr[0], addr[0] + 1000, size[0])
            for addr, size in zip(addrs, sizes, strict=True)
        ]
        return host_addrs, copies

    def commit_in(self, copies):
        self.committed = list(copies)


def _service(pool):
    service = MooncakeStoreService(_FakeStore())
    service.host_staging = pool
    return service


def test_put_with_staging_chunks_and_rewrites_addrs():
    service = _service(_FakePool())
    keys = ["k0", "k1", "k2"]
    addrs = [[10], [20], [30]]
    sizes = [[10], [10], [10]]

    assert service.put(keys, addrs, sizes, None) == [0, 0, 0]

    # Capacity 20 fits two 10-byte keys, so the batch is split in two.
    assert [len(call[0]) for call in service.store.put_calls] == [2, 1]
    assert service.store.put_calls[0][1] == [[1010], [1020]]
    assert service.store.put_calls[1][1] == [[1030]]


def test_get_with_staging_commits_into_device():
    pool = _FakePool()
    service = _service(pool)
    keys = ["k0", "k1"]
    addrs = [[10], [20]]
    sizes = [[10], [10]]

    assert service.get(keys, addrs, sizes) == [1, 1]

    assert service.store.get_calls[0][1] == [[1010], [1020]]
    assert pool.committed == [(10, 1010, 10), (20, 1020, 10)]


def test_without_staging_calls_the_store_directly():
    service = MooncakeStoreService(_FakeStore())
    keys = ["k0"]
    addrs = [[10]]
    sizes = [[10]]

    assert service.put(keys, addrs, sizes, None) == [0]
    assert service.store.put_calls[0][1] == [[10]]

    assert service.get(keys, addrs, sizes) == [1]
    assert service.store.get_calls[0][1] == [[10]]


def test_staging_keeps_the_per_key_result_contract():
    """A short result list from the store still maps to one entry per key."""

    class _DroppingStore(_FakeStore):
        def batch_get_into_multi_buffers(self, keys, addrs, sizes):
            super().batch_get_into_multi_buffers(keys, addrs, sizes)
            return []

    service = MooncakeStoreService(_DroppingStore())
    service.host_staging = _FakePool()

    assert service.get(["k0"], [[10]], [[10]]) == [-1]
