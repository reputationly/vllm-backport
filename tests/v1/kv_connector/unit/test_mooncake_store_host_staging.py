# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the Mooncake host-staging transfer path."""

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import host_staging
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.host_staging import (
    HostStagingPool,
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


class _StagingStore:
    """Minimal store stub: hands out one mem-pool region and accepts it."""

    def __init__(self, base: int = 0x7000_0000_0000) -> None:
        self.base = base

    def alloc_from_mem_pool(self, size: int) -> int:
        return self.base

    def register_buffer(self, addr: int, size: int) -> int:
        return 0


def _staging_pool(monkeypatch, device_addrs: set[int]):
    """Build a pool whose cudart is faked and whose device set is known."""
    calls: list[tuple[int, int, int, int]] = []
    device = set(device_addrs)

    def fake_memcpy(dst, src, size, kind):
        calls.append((dst, src, size, kind))
        return 0

    monkeypatch.setattr(host_staging, "_load_cudart_memcpy", lambda: fake_memcpy)

    def probe(addr):
        return host_staging._CUDA_MEMORY_TYPE_DEVICE if addr in device else host_staging._CUDA_MEMORY_TYPE_HOST

    monkeypatch.setattr(host_staging, "_load_cudart_pointer_attributes", lambda: probe)
    pool = HostStagingPool(_StagingStore(), 1 << 20, from_mem_pool=True)
    return pool, calls


def test_stage_out_uses_device_copy_for_device_payloads(monkeypatch):
    device_addr = 0x7F00_0000_0000
    pool, calls = _staging_pool(monkeypatch, {device_addr})
    pool.stage_out([[device_addr]], [[4096]])
    assert [c[3] for c in calls] == [host_staging._CUDA_MEMCPY_DEVICE_TO_HOST]


def test_stage_out_uses_host_copy_for_host_resident_payloads(monkeypatch):
    """DeepSeek's host-resident KV groups hand out host pointers.

    A device-to-host copy from such a pointer fails with
    cudaErrorInvalidValue, which used to abort the whole save.
    """
    host_addr = 0x416C_890A_60
    pool, calls = _staging_pool(monkeypatch, set())
    pool.stage_out([[host_addr]], [[26880]])
    assert [c[3] for c in calls] == [host_staging._CUDA_MEMCPY_HOST_TO_HOST]


def test_stage_out_mixes_device_and_host_payloads(monkeypatch):
    device_addr, host_addr = 0x7F00_0000_0000, 0x416C_890A_60
    pool, calls = _staging_pool(monkeypatch, {device_addr})
    host_addrs = pool.stage_out([[device_addr], [host_addr]], [[128], [256]])
    kinds = [c[3] for c in calls]
    assert kinds == [
        host_staging._CUDA_MEMCPY_DEVICE_TO_HOST,
        host_staging._CUDA_MEMCPY_HOST_TO_HOST,
    ]
    # The second payload is staged right after the first.
    assert host_addrs[0][0] + 128 == host_addrs[1][0]


def test_commit_in_uses_host_to_device_for_device_targets(monkeypatch):
    device_addr = 0x7F00_0000_0000
    pool, calls = _staging_pool(monkeypatch, {device_addr})
    pool.commit_in([(device_addr, 0x7000_0000_0000, 512)])
    assert [c[3] for c in calls] == [host_staging._CUDA_MEMCPY_HOST_TO_DEVICE]


def test_commit_in_uses_host_copy_for_host_targets(monkeypatch):
    host_addr = 0x416C_890A_60
    pool, calls = _staging_pool(monkeypatch, set())
    pool.commit_in([(host_addr, 0x7000_0000_0000, 512)])
    assert [c[3] for c in calls] == [host_staging._CUDA_MEMCPY_HOST_TO_HOST]
