# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared configuration and setup for EC and KV Mooncake Store clients."""

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Literal

import regex as re

from vllm.logger import init_logger

logger = init_logger(__name__)

DEFAULT_GLOBAL_SEGMENT_SIZE = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_LOCAL_BUFFER_SIZE = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_TENANT_ID = "default"


MooncakeMode = Literal["embedded", "standalone-store", "dummy"]


@dataclass(slots=True)
class MooncakeStoreConfig:
    """Configuration for MooncakeDistributedStore.

    `mode` selects the topology:

    * `embedded` - each rank contributes `global_segment_size` in-process;
    * `standalone-store` - the rank contributes 0 and an external
      `mooncake_client` owns the pool and the SSD tier, but the rank still
      issues the data-plane operations from its own process;
    * `dummy` - the rank attaches to a node-local `mooncake_client` through
      `setup_dummy()`, so the client relays every store operation and a
      same-host save/load never becomes a cross-process RDMA WRITE issued by
      the inference process. The dummy client can only map buffers allocated
      from its own mem pool, so callers must stage payloads through
      `alloc_from_mem_pool()` (see the KV connector's host staging pool).
    """

    metadata_server: str
    master_server_address: str
    protocol: str
    device_name: str
    mode: MooncakeMode = "embedded"
    global_segment_size: int = DEFAULT_GLOBAL_SEGMENT_SIZE
    local_buffer_size: int = DEFAULT_LOCAL_BUFFER_SIZE
    enable_offload: bool = False
    tenant_id: str = DEFAULT_TENANT_ID
    # ``device_name`` of each physical GPU's store client, indexed by
    # physical GPU ID. Replaces ``device_name`` when set.
    device_name_per_gpu: list[str] | None = None
    # `dummy` mode only: RPC endpoint of the node-local `mooncake_client`.
    client_server_address: str = ""
    # `dummy` mode only: sizes handed to `setup_dummy()`. The mem pool backs
    # every buffer the client has to map, including the host staging pool.
    dummy_mem_pool_size: int = DEFAULT_LOCAL_BUFFER_SIZE
    dummy_local_buffer_size: int = DEFAULT_LOCAL_BUFFER_SIZE
    # `dummy` mode only: how long to keep retrying `setup_dummy()` while the
    # node-local client is still starting, and the interval between attempts.
    dummy_connect_timeout_s: float = 300.0
    dummy_connect_retry_s: float = 2.0

    def __post_init__(self) -> None:
        if self.mode not in ("embedded", "standalone-store", "dummy"):
            raise ValueError(f"unknown Mooncake mode: {self.mode!r}")
        names = self.device_name_per_gpu
        if names is not None:
            if self.device_name:
                raise ValueError("set device_name or device_name_per_gpu, not both")
            if not (
                isinstance(names, list)
                and names
                and all(isinstance(name, str) and name.strip() for name in names)
            ):
                raise ValueError(
                    "device_name_per_gpu must be a non-empty list of device names"
                )
        if self.local_buffer_size <= 0:
            raise ValueError("local_buffer_size must be > 0")
        if self.mode == "embedded" and self.global_segment_size == 0:
            raise ValueError("embedded mode requires global_segment_size > 0")
        if self.mode == "standalone-store" and self.global_segment_size != 0:
            raise ValueError("standalone-store mode requires global_segment_size == 0")
        if self.mode == "dummy":
            if not self.client_server_address:
                raise ValueError(
                    "dummy mode requires client_server_address, e.g. "
                    "'127.0.0.1:50052' for the node-local mooncake_client"
                )
            if "$" in self.client_server_address:
                raise ValueError(
                    "dummy mode client_server_address has an unexpanded "
                    f"environment variable: {self.client_server_address!r}"
                )
            if self.dummy_mem_pool_size <= 0:
                raise ValueError("dummy_mem_pool_size must be > 0")
            if self.dummy_local_buffer_size <= 0:
                raise ValueError("dummy_local_buffer_size must be > 0")
            if self.dummy_connect_timeout_s < 0 or self.dummy_connect_retry_s <= 0:
                raise ValueError(
                    "dummy_connect_timeout_s must be >= 0 and "
                    "dummy_connect_retry_s must be > 0"
                )

    @staticmethod
    def from_file(file_path: str) -> "MooncakeStoreConfig":
        with open(file_path) as file:
            config = json.load(file)
        return MooncakeStoreConfig(
            metadata_server=config.get("metadata_server", ""),
            master_server_address=config.get("master_server_address", ""),
            protocol=config.get("protocol", "rdma"),
            device_name=config.get("device_name", ""),
            mode=config.get("mode", "embedded"),
            global_segment_size=_parse_size(
                config.get("global_segment_size", DEFAULT_GLOBAL_SEGMENT_SIZE)
            ),
            local_buffer_size=_parse_size(
                config.get("local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE)
            ),
            enable_offload=bool(config.get("enable_offload", False)),
            tenant_id=_normalize_tenant_id(config.get("tenant_id", DEFAULT_TENANT_ID)),
            device_name_per_gpu=config.get("device_name_per_gpu"),
            client_server_address=os.path.expandvars(
                config.get("client_server_address", "")
            ),
            dummy_mem_pool_size=_parse_size(
                config.get("dummy_mem_pool_size", DEFAULT_LOCAL_BUFFER_SIZE)
            ),
            dummy_local_buffer_size=_parse_size(
                config.get("dummy_local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE)
            ),
            dummy_connect_timeout_s=float(config.get("dummy_connect_timeout_s", 300)),
            dummy_connect_retry_s=float(config.get("dummy_connect_retry_s", 2)),
        )

    @staticmethod
    def load_from_config() -> "MooncakeStoreConfig":
        config_path = os.getenv("MOONCAKE_CONFIG_PATH")
        if not config_path:
            raise ValueError(
                "The environment variable 'MOONCAKE_CONFIG_PATH' is not set."
            )
        return MooncakeStoreConfig.from_file(config_path)


def _normalize_tenant_id(value: Any) -> str:
    if value is None:
        return DEFAULT_TENANT_ID
    if not isinstance(value, str):
        raise TypeError(
            f"tenant_id must be a string or null, got {type(value).__name__}: {value!r}"
        )
    tenant_id = value.strip()
    return tenant_id if tenant_id else DEFAULT_TENANT_ID


def _parse_size(value: Any) -> int:
    """Parse storage size strings with units: GB, MB, KB, B."""
    if isinstance(value, int):
        return value
    if not isinstance(value, str):
        try:
            return int(value)
        except (TypeError, ValueError) as e:
            raise TypeError(f"Unsupported type for size: {type(value)}") from e

    cleaned = value.strip().lower()
    if not cleaned:
        raise ValueError("Size cannot be empty.")

    unit_multipliers = {
        "gb": 1024**3,
        "mb": 1024**2,
        "kb": 1024,
        "b": 1,
    }
    match = re.match(r"^\s*([\d.]+)\s*(gb|mb|kb|b)?\s*$", cleaned)
    if not match:
        raise ValueError(f"Invalid format: '{value}'")

    number_str = match.group(1)
    unit = match.group(2) or "b"
    multiplier = unit_multipliers[unit]

    try:
        numeric_value = float(number_str)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric value '{number_str}' in: '{value}'") from exc
    return int(numeric_value * multiplier)


def _device_name_for_current_gpu(config: MooncakeStoreConfig) -> str:
    if config.device_name_per_gpu is None:
        return config.device_name
    import torch

    from vllm.platforms import current_platform

    gpu = current_platform.visible_device_id_to_physical_device_id(
        torch.accelerator.current_device_index()
    )
    if gpu >= len(config.device_name_per_gpu):
        raise ValueError(f"device_name_per_gpu has no entry for physical GPU {gpu}")
    return config.device_name_per_gpu[gpu]


def _setup_dummy_with_retry(store: Any, config: MooncakeStoreConfig) -> None:
    """Attach to the node-local `mooncake_client`, retrying while it starts.

    `setup_dummy()` fails immediately when the client's RPC endpoint is not
    reachable yet. A worker that comes up before its node-local client is a
    normal deployment ordering, not a fatal error, so retry until the deadline
    instead of failing the engine.
    """
    deadline = time.monotonic() + config.dummy_connect_timeout_s
    attempt = 0
    while True:
        attempt += 1
        ret = store.setup_dummy(
            config.dummy_mem_pool_size,
            config.dummy_local_buffer_size,
            config.client_server_address,
        )
        if ret == 0:
            logger.info(
                "Mooncake dummy mode: attached to client %s "
                "(mem_pool=%d, local_buffer=%d)",
                config.client_server_address,
                config.dummy_mem_pool_size,
                config.dummy_local_buffer_size,
            )
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Mooncake dummy mode: client {config.client_server_address} "
                f"still unreachable after {attempt} attempt(s) in "
                f"{config.dummy_connect_timeout_s:.0f}s (rc={ret})"
            )
        if attempt == 1 or attempt % 10 == 0:
            logger.warning(
                "Mooncake dummy mode: client %s not reachable yet (attempt %d, "
                "rc=%d); retrying every %.1fs up to %.0fs",
                config.client_server_address,
                attempt,
                ret,
                config.dummy_connect_retry_s,
                config.dummy_connect_timeout_s,
            )
        time.sleep(config.dummy_connect_retry_s)


def setup_mooncake_store(
    store: Any,
    config: MooncakeStoreConfig,
    local_hostname: str,
    engine: Any | None = None,
) -> None:
    """Initialize a native Store, preserving explicit tenant configuration.

    `engine` is an existing Mooncake `TransferEngine` (the object returned
    by `TransferEngine.get_engine()`). When it is set, the store client uses
    that engine instead of creating its own.

    Args:
        store: Native `MooncakeDistributedStore`.
        config: Store topology and connection settings.
        local_hostname: Hostname, or `host:port`, advertised for this client.
        engine: Inner TransferEngine to reuse. `None` creates one inside setup.

    Raises:
        RuntimeError: Store setup failed, or this Mooncake build cannot reuse
            an existing TransferEngine.

    """
    if config.mode == "dummy":
        # The client owns the segment; this process only relays operations.
        _setup_dummy_with_retry(store, config)
        return

    setup_kwargs: dict[str, Any] = {}
    if config.tenant_id != DEFAULT_TENANT_ID:
        setup_kwargs["tenant_id"] = config.tenant_id
    if engine is not None:
        setup_kwargs["engine"] = engine
    rdma_devices = "" if engine is not None else _device_name_for_current_gpu(config)
    try:
        ret = store.setup(
            local_hostname,
            config.metadata_server,
            config.global_segment_size,
            config.local_buffer_size,
            config.protocol,
            rdma_devices,
            config.master_server_address,
            **setup_kwargs,
        )
    except TypeError as exc:
        if engine is None:
            raise
        raise RuntimeError(
            "Reusing an existing TransferEngine requires a mooncake-transfer-engine "
            "build whose MooncakeDistributedStore.setup accepts engine=."
        ) from exc
    if ret != 0:
        raise RuntimeError("Initialize MooncakeDistributedStore failed.")
