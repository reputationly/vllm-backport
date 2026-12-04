# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pinned host staging for Mooncake store KV transfers.

Mooncake's GPUDirect path is not usable on every platform: on A100 with
ConnectX-6 Dx the zero-copy path fails with a local protection error even
though the MR is registered and the lkey/PD match, while host-memory
transfers over the same PD and connections succeed. Staging copies KV slices
through a registered pinned host buffer and transfers those instead, trading
one device copy for a working RDMA data path.
"""

import ctypes
import glob
import re
from collections.abc import Callable
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_CUDA_MEMCPY_HOST_TO_HOST = 0
_CUDA_MEMCPY_HOST_TO_DEVICE = 1
_CUDA_MEMCPY_DEVICE_TO_HOST = 2
_CUDA_MEMORY_TYPE_HOST = 1
_CUDA_MEMORY_TYPE_DEVICE = 2

_SIZE_UNITS = {
    "b": 1,
    "kb": 1024,
    "kib": 1024,
    "mb": 1024**2,
    "mib": 1024**2,
    "gb": 1024**3,
    "gib": 1024**3,
}


def parse_size(value: Any) -> int:
    """Parse a byte-size setting such as ``1GB``, ``512MiB`` or ``131072``."""
    if isinstance(value, int):
        return value
    if not isinstance(value, str):
        return int(value)
    cleaned = value.strip().lower()
    if not cleaned:
        raise ValueError("Size cannot be empty")
    match = re.fullmatch(r"([\d.]+)\s*([a-z]*)", cleaned)
    if match is None:
        raise ValueError(f"Invalid size: {value!r}")
    number, unit = match.groups()
    if not unit:
        return int(float(number))
    if unit not in _SIZE_UNITS:
        raise ValueError(f"Unknown size unit {unit!r} in {value!r}")
    return int(float(number) * _SIZE_UNITS[unit])


def split_by_capacity(
    sizes: list[list[int]], capacity_bytes: int
) -> list[tuple[int, int]]:
    """Split key ranges so each chunk's total payload fits the capacity."""
    chunks: list[tuple[int, int]] = []
    start = 0
    used = 0
    for index, key_sizes in enumerate(sizes):
        key_bytes = sum(key_sizes)
        if key_bytes > capacity_bytes:
            raise ValueError(
                f"Key payload {key_bytes} exceeds staging capacity {capacity_bytes}"
            )
        if used and used + key_bytes > capacity_bytes:
            chunks.append((start, index))
            start = index
            used = 0
        used += key_bytes
    if start < len(sizes):
        chunks.append((start, len(sizes)))
    return chunks


def _load_cudart_memcpy() -> Callable[..., int]:
    """Resolve cudaMemcpy directly from libcudart via ctypes.

    torch's cudart binding does not expose cudaMemcpy on every version, so the
    staging pool calls the runtime library itself.
    """
    candidates: list[str] = []
    cuda_version = getattr(torch.version, "cuda", None)
    if cuda_version:
        candidates.append(f"libcudart.so.{cuda_version.split('.')[0]}")
    candidates.append("libcudart.so")
    candidates.extend(
        glob.glob("/usr/local/cuda*/lib64/libcudart.so*")
        + glob.glob("/usr/lib/aarch64-linux-gnu/libcudart.so*")
    )

    library = None
    for name in candidates:
        try:
            library = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if library is None:
        raise RuntimeError("libcudart not found; cannot stage KV through host")

    memcpy = library.cudaMemcpy
    memcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    memcpy.restype = ctypes.c_int
    return memcpy


def _load_cudart_pointer_attributes() -> Callable[[int], int | None] | None:
    """Resolve cudaPointerGetAttributes and return a memory-type probe.

    The staging pool copies payloads in both directions, and a payload is not
    always device memory: DeepSeek's host-resident KV groups hand out host
    pointers. Classifying the peer pointer lets the pool pick the right copy
    direction instead of issuing a device copy from host memory, which fails
    with ``cudaErrorInvalidValue``.
    """
    candidates: list[str] = []
    cuda_version = getattr(torch.version, "cuda", None)
    if cuda_version:
        candidates.append(f"libcudart.so.{cuda_version.split('.')[0]}")
    candidates.append("libcudart.so")
    candidates.extend(
        glob.glob("/usr/local/cuda*/lib64/libcudart.so*")
        + glob.glob("/usr/lib/aarch64-linux-gnu/libcudart.so*")
    )
    library = None
    for name in candidates:
        try:
            library = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if library is None:
        return None
    try:
        get_attrs = library.cudaPointerGetAttributes
    except AttributeError:
        return None
    get_attrs.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    get_attrs.restype = ctypes.c_int

    def probe(addr: int) -> int | None:
        # cudaPointerAttributes starts with the memory type; a 64-byte zeroed
        # buffer covers every runtime version's struct layout.
        attrs = (ctypes.c_ubyte * 64)()
        rc = get_attrs(ctypes.byref(attrs), ctypes.c_void_p(addr))
        if rc != 0:
            return None
        return int.from_bytes(bytes(attrs[:4]), "little")

    return probe


class HostStagingPool:
    """Host buffer registered with Mooncake for staging KV payloads.

    `from_mem_pool` is used by `mode: dummy`: a dummy client can only map
    shared-memory segments it was told about, so the buffer is allocated from
    Mooncake's mem pool (`alloc_from_mem_pool`) instead of being a torch pinned
    allocation.
    """

    def __init__(
        self, store: Any, capacity_bytes: int, from_mem_pool: bool = False
    ) -> None:
        if capacity_bytes <= 0:
            raise ValueError("host_staging_bytes must be positive")
        self.capacity_bytes = capacity_bytes
        if from_mem_pool:
            addr = int(store.alloc_from_mem_pool(capacity_bytes))
            if addr == 0:
                raise RuntimeError(
                    f"alloc_from_mem_pool({capacity_bytes}) failed for the "
                    f"host staging pool"
                )
            self.buffer: torch.Tensor | None = None
            self.base_addr = addr
        else:
            self.buffer = torch.empty(
                capacity_bytes, dtype=torch.uint8, pin_memory=True
            )
            self.base_addr = self.buffer.data_ptr()
        ret = store.register_buffer(self.base_addr, capacity_bytes)
        if ret != 0:
            raise RuntimeError(
                f"register_buffer failed for host staging buffer "
                f"(addr={self.base_addr:#x}, len={capacity_bytes}): {ret}"
            )
        self._memcpy_fn = _load_cudart_memcpy()
        self._pointer_probe = _load_cudart_pointer_attributes()
        self._is_device_cache: dict[int, bool] = {}

    def _is_device(self, addr: int) -> bool:
        """Whether `addr` is device memory; unknown pointers count as host."""
        cached = self._is_device_cache.get(addr)
        if cached is not None:
            return cached
        memory_type = None if self._pointer_probe is None else self._pointer_probe(addr)
        is_device = memory_type == _CUDA_MEMORY_TYPE_DEVICE
        self._is_device_cache[addr] = is_device
        return is_device

    def _copy_kind(self, device_kind: int, host_kind: int, addr: int) -> int:
        return device_kind if self._is_device(addr) else host_kind

    def _memcpy(self, dst: int, src: int, size: int, kind: int) -> None:
        err = self._memcpy_fn(dst, src, size, kind)
        if err != 0:
            raise RuntimeError(
                f"cudaMemcpy failed (dst={dst:#x}, src={src:#x}, "
                f"size={size}, kind={kind}): {err}"
            )

    def stage_out(
        self, addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[list[int]]:
        """Copy device payloads into the staging buffer and return its addrs."""
        host_addrs: list[list[int]] = []
        offset = 0
        for key_addrs, key_sizes in zip(addrs, sizes, strict=True):
            key_host: list[int] = []
            for addr, size in zip(key_addrs, key_sizes, strict=True):
                dst = self.base_addr + offset
                kind = self._copy_kind(
                    _CUDA_MEMCPY_DEVICE_TO_HOST,
                    _CUDA_MEMCPY_HOST_TO_HOST,
                    addr,
                )
                self._memcpy(dst, addr, size, kind)
                key_host.append(dst)
                offset += size
            host_addrs.append(key_host)
        return host_addrs

    def stage_in(
        self, addrs: list[list[int]], sizes: list[list[int]]
    ) -> tuple[list[list[int]], list[tuple[int, int, int]]]:
        """Allocate staging addrs and return the copies to run after transfer."""
        host_addrs: list[list[int]] = []
        copies: list[tuple[int, int, int]] = []
        offset = 0
        for key_addrs, key_sizes in zip(addrs, sizes, strict=True):
            key_host: list[int] = []
            for addr, size in zip(key_addrs, key_sizes, strict=True):
                host_addr = self.base_addr + offset
                key_host.append(host_addr)
                copies.append((addr, host_addr, size))
                offset += size
            host_addrs.append(key_host)
        return host_addrs, copies

    def commit_in(self, copies: list[tuple[int, int, int]]) -> None:
        """Copy staged payloads back into the device buffers."""
        for target_addr, host_addr, size in copies:
            kind = self._copy_kind(
                _CUDA_MEMCPY_HOST_TO_DEVICE,
                _CUDA_MEMCPY_HOST_TO_HOST,
                target_addr,
            )
            self._memcpy(target_addr, host_addr, size, kind)
