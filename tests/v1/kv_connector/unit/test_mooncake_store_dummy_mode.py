# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Mooncake store dummy mode (node-local mooncake_client)."""

import json

import pytest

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
        MooncakeStoreWorker._reject_host_staging(
            _extra_config(host_staging=True, host_staging_bytes="1GB")
        )


def test_default_config_is_accepted():
    """Without an explicit request nothing is rejected, so the connector
    registers device KV tensors with the store client instead."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
        MooncakeStoreWorker,
    )

    assert MooncakeStoreWorker._reject_host_staging(_extra_config()) is None
    assert (
        MooncakeStoreWorker._reject_host_staging(_extra_config(host_staging=False))
        is None
    )


def test_prerelease_below_the_device_buffer_version_is_rejected(monkeypatch):
    """0.3.13rc2 must not pass: a pre-release sorts below the final 0.3.14."""
    from packaging.version import Version

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker

    monkeypatch.setattr(
        worker, "_mooncake_runtime_version", lambda: Version("0.3.13rc2")
    )
    assert worker._mooncake_runtime_version() < Version(
        worker.MIN_MOONCAKE_DEVICE_BUFFER_VERSION
    )


def test_post_release_above_the_device_buffer_version_is_accepted(monkeypatch):
    from packaging.version import Version

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker

    monkeypatch.setattr(
        worker, "_mooncake_runtime_version", lambda: Version("0.3.14.post1")
    )
    assert worker._mooncake_runtime_version() >= Version(
        worker.MIN_MOONCAKE_DEVICE_BUFFER_VERSION
    )


def test_mooncake_version_parser_handles_suffixes(monkeypatch):
    from importlib import metadata

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker

    def fake_version(name):
        if name == "mooncake-transfer-engine-cuda13":
            return "0.3.14.post1"
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", fake_version)
    from packaging.version import Version

    parsed = worker._mooncake_runtime_version()
    assert parsed == Version("0.3.14.post1")
    assert parsed >= Version(worker.MIN_MOONCAKE_DEVICE_BUFFER_VERSION)


def test_dummy_mode_rejects_reuse_pd_transfer_engine():
    """A dummy rank uses its node-local client, so the pooled engine knob is
    meaningless; silently ignoring it hides a misconfiguration."""
    import inspect

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker

    source = inspect.getsource(worker.MooncakeStoreWorker.__init__)
    assert "reuse_pd_transfer_engine is not supported in dummy mode" in source


def test_dummy_mode_caps_each_get_below_the_client_buffer(monkeypatch):
    """A request-sized GET overflows the node client's shared staging buffer
    (INVALID_PARAMS); dummy mode must split loads into byte-capped batches."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker

    monkeypatch.setenv("VLLM_MOONCAKE_DUMMY_GET_MAX_BYTES", str(64 * 1024**2))
    budget = worker.MooncakeStoreWorker._load_get_budget_bytes(_dummy_config())
    assert budget == 64 * 1024**2

    # 1217 keys of ~0.98 MB: one MiniMax rank's GET for a 155K-token prompt.
    key_bytes = 983_040
    keys = [f"k{i}" for i in range(1217)]
    batches, oversize = worker._split_disk_offload_load_batches(
        keys,
        [[i] for i in range(len(keys))],
        [[key_bytes] for _ in keys],
        worker._get_usable_disk_offload_buffer_budget_bytes(budget),
        budget,
    )
    assert oversize is None
    assert [k for batch_keys, _, _ in batches for k in batch_keys] == keys
    assert all(len(b) * key_bytes <= budget for b, _, _ in batches)


def test_embedded_mode_keeps_single_get_loads():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker

    config = _dummy_config(mode="embedded", client_server_address="")
    assert worker.MooncakeStoreWorker._load_get_budget_bytes(config) is None
