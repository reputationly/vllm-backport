# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Mooncake store dummy mode (node-local mooncake_client)."""

import json

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    host_staging,
)
from vllm.distributed.mooncake_store import (
    MooncakeStoreConfig,
    setup_mooncake_store,
)


def _dummy_config(**overrides) -> MooncakeStoreConfig:
    base = {
        "metadata_server": "P2PHANDSHAKE",
        "master_server_address": "10.0.0.218:50061",
        "protocol": "rdma",
        "device_name": "mlx5_0",
        "mode": "dummy",
        "client_server_address": "127.0.0.1:50052",
    }
    base.update(overrides)
    return MooncakeStoreConfig(**base)


def test_dummy_mode_requires_client_server_address():
    with pytest.raises(ValueError, match="requires client_server_address"):
        _dummy_config(client_server_address="")


def test_dummy_mode_rejects_unexpanded_env_var():
    with pytest.raises(ValueError, match="unexpanded environment variable"):
        _dummy_config(client_server_address="${VLLM_HOST_IP}:50052")


def test_dummy_mode_rejects_nonpositive_pool_sizes():
    with pytest.raises(ValueError, match="dummy_mem_pool_size"):
        _dummy_config(dummy_mem_pool_size=0)
    with pytest.raises(ValueError, match="dummy_local_buffer_size"):
        _dummy_config(dummy_local_buffer_size=0)


def test_from_file_expands_client_server_address(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_HOST_IP", "10.0.0.158")
    config_path = tmp_path / "mooncake.json"
    config_path.write_text(
        json.dumps(
            {
                "mode": "dummy",
                "metadata_server": "P2PHANDSHAKE",
                "master_server_address": "10.0.0.218:50061",
                "client_server_address": "${VLLM_HOST_IP}:50052",
                "dummy_mem_pool_size": "1GB",
                "dummy_local_buffer_size": "512MB",
                "dummy_connect_timeout_s": 30,
            }
        )
    )

    config = MooncakeStoreConfig.from_file(str(config_path))

    assert config.client_server_address == "10.0.0.158:50052"
    assert config.dummy_mem_pool_size == 1024**3
    assert config.dummy_local_buffer_size == 512 * 1024**2
    assert config.dummy_connect_timeout_s == 30.0


class _FakeStore:
    """Fails `setup_dummy()` a fixed number of times before succeeding."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0
        self.setup_args = None

    def setup_dummy(self, mem_pool_size, local_buffer_size, address):
        self.calls += 1
        self.setup_args = (mem_pool_size, local_buffer_size, address)
        return 0 if self.calls > self.failures else -1

    def setup(self, *args, **kwargs):
        raise AssertionError("dummy mode must not call setup()")


def test_setup_retries_until_the_client_is_reachable():
    store = _FakeStore(failures=3)
    config = _dummy_config(
        dummy_mem_pool_size=1024,
        dummy_local_buffer_size=2048,
        dummy_connect_timeout_s=5.0,
        dummy_connect_retry_s=0.001,
    )

    setup_mooncake_store(store, config, local_hostname="ignored")

    assert store.calls == 4
    assert store.setup_args == (1024, 2048, "127.0.0.1:50052")


def test_setup_gives_up_after_the_deadline():
    store = _FakeStore(failures=10**6)
    config = _dummy_config(dummy_connect_timeout_s=0.0, dummy_connect_retry_s=0.001)

    with pytest.raises(RuntimeError, match="still unreachable"):
        setup_mooncake_store(store, config, local_hostname="ignored")

    assert store.calls == 1


class _MemPoolStore:
    def __init__(self, addr: int = 0x1000) -> None:
        self.addr = addr
        self.register_calls: list[tuple[int, int]] = []

    def alloc_from_mem_pool(self, size: int) -> int:
        self.alloc_size = size
        return self.addr

    def register_buffer(self, addr: int, size: int) -> int:
        self.register_calls.append((addr, size))
        return 0


def test_staging_pool_can_allocate_from_the_store_mem_pool(monkeypatch):
    monkeypatch.setattr(host_staging, "_load_cudart_memcpy", lambda: object())
    store = _MemPoolStore(addr=0x2000)

    pool = host_staging.HostStagingPool(store, 4096, from_mem_pool=True)

    assert store.alloc_size == 4096
    assert pool.base_addr == 0x2000
    assert pool.buffer is None
    assert store.register_calls == [(0x2000, 4096)]


def test_staging_pool_rejects_a_failed_mem_pool_allocation(monkeypatch):
    monkeypatch.setattr(host_staging, "_load_cudart_memcpy", lambda: object())

    with pytest.raises(RuntimeError, match="alloc_from_mem_pool"):
        host_staging.HostStagingPool(_MemPoolStore(addr=0), 4096, from_mem_pool=True)


def _extra_config(**overrides):
    """Minimal kv_connector_extra_config for staging validation tests."""
    base = {"save_decode_cache": True}
    base.update(overrides)
    return base


def test_dummy_mode_rejects_host_staging():
    """host_staging would re-enable the vLLM-side pool the client makes redundant."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
        MooncakeStoreWorker,
    )

    with pytest.raises(ValueError, match="host_staging is no longer supported"):
        MooncakeStoreWorker._parse_host_staging_bytes(
            _extra_config(host_staging=True, host_staging_bytes="1GB")
        )


def test_default_config_disables_host_staging():
    """Without an explicit request the staging capacity must be zero, so the
    connector registers device KV tensors with the store client instead."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
        MooncakeStoreWorker,
    )

    assert MooncakeStoreWorker._parse_host_staging_bytes(_extra_config()) == 0
    assert (
        MooncakeStoreWorker._parse_host_staging_bytes(_extra_config(host_staging=False))
        == 0
    )
