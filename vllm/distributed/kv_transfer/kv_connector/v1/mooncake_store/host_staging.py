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
_CUDA_HOST_REGISTER_DEFAULT = 0
# Mooncake registers the staging region as one memory region; slice addresses
# handed to the client must stay aligned so an RDMA access never straddles a
# registration boundary.
_STAGING_ALIGNMENT = 4096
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


def _align_up(value: int, alignment: int) -> int:
    """Round `value` up to the next multiple of `alignment`."""
    return (value + alignment - 1) // alignment * alignment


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



def _loaded_cudart_paths() -> list[str]:
    """Paths of libcudart instances already mapped into this process."""
    paths: list[str] = []
    try:
        with open("/proc/self/maps") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) < 6 or "libcudart" not in parts[-1]:
                    continue
                if parts[-1] not in paths:
                    paths.append(parts[-1])
    except OSError:
        return []
    return paths


def _cudart_candidates() -> list[str]:
    """libcudart paths to try, torch's own instance first.

    Copying through a runtime instance torch did not initialize leaves the two
    instances with separate current-device state and separate CUDA primary
    contexts on the same GPU, which both breaks pointer validity and doubles the
    per-GPU context footprint. Prefer an instance that is already mapped, and
    among those the toolkit one rather than a pip-bundled copy.
    """
    already_loaded = _loaded_cudart_paths()
    bundled_suffixes = ("site-packages", ".libs")
    candidates = sorted(
        already_loaded,
        key=lambda path: (any(s in path for s in bundled_suffixes),),
    )
    cuda_version = getattr(torch.version, "cuda", None)
    if cuda_version:
        candidates.append(f"libcudart.so.{cuda_version.split('.')[0]}")
    candidates.append("libcudart.so")
    candidates.extend(
        glob.glob("/usr/local/cuda*/lib64/libcudart.so*")
        + glob.glob("/usr/lib/aarch64-linux-gnu/libcudart.so*")
    )
    return candidates


def _load_cudart_memcpy() -> Callable[..., int]:
    """Resolve cudaMemcpy directly from libcudart via ctypes.

    torch's cudart binding does not expose cudaMemcpy on every version, so the
    staging pool calls the runtime library itself.
    """
    candidates = _cudart_candidates()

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

    def probe(addr: int) -> tuple[int, int] | None:
        # cudaPointerAttributes starts with the memory type; a 64-byte zeroed
        # buffer covers every runtime version's struct layout.
        attrs = (ctypes.c_ubyte * 64)()
        rc = get_attrs(ctypes.byref(attrs), ctypes.c_void_p(addr))
        if rc != 0:
            return None
        memory_type = int.from_bytes(bytes(attrs[:4]), "little")
        device_id = int.from_bytes(bytes(attrs[4:8]), "little")
        return memory_type, device_id

    return probe



def _load_cudart_set_device() -> Callable[[int], int] | None:
    """Resolve cudaSetDevice for the runtime instance the pool copies with.

    A ctypes-loaded runtime instance keeps its own current-device state, so a
    copy involving a pointer on GPU N fails with cudaErrorInvalidValue unless
    the device is set on that instance first.
    """
    for name in _cudart_candidates():
        try:
            library = ctypes.CDLL(name)
        except OSError:
            continue
        try:
            set_device = library.cudaSetDevice
        except AttributeError:
            continue
        set_device.argtypes = [ctypes.c_int]
        set_device.restype = ctypes.c_int
        return set_device
    return None



def _load_cudart_host_register() -> Callable[[int, int, int], int] | None:
    """Resolve cudaHostRegister for the dummy-mode staging buffer.

    A dummy-mode mem pool hands out memfd-backed shared memory, which the CUDA
    runtime does not know about; registering it makes the region a valid copy
    target on every path.
    """
    for name in _cudart_candidates():
        try:
            library = ctypes.CDLL(name)
        except OSError:
            continue
        try:
            register = library.cudaHostRegister
        except AttributeError:
            continue
        register.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        register.restype = ctypes.c_int
        return register
    return None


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
        host_register = _load_cudart_host_register()
        if host_register is not None:
            rc = host_register(self.base_addr, capacity_bytes, _CUDA_HOST_REGISTER_DEFAULT)
            if rc == 0:
                logger.info(
                    "Registered the host staging buffer with CUDA (%d bytes)",
                    capacity_bytes,
                )
            else:
                logger.warning(
                    "cudaHostRegister failed for the host staging buffer "
                    "(addr=%#x, len=%d): %d",
                    self.base_addr,
                    capacity_bytes,
                    rc,
                )
        self._pointer_probe = _load_cudart_pointer_attributes()
        self._is_device_cache: dict[int, bool] = {}
        self._set_device = _load_cudart_set_device()
        self._runtime_device: int | None = None

    def _is_device(self, addr: int) -> bool:
        """Whether `addr` is device memory; unknown pointers count as host."""
        cached = self._is_device_cache.get(addr)
        if cached is not None:
            return cached
        probed = None if self._pointer_probe is None else self._pointer_probe(addr)
        is_device = probed is not None and probed[0] == _CUDA_MEMORY_TYPE_DEVICE
        self._is_device_cache[addr] = is_device
        return is_device

    def _align_device(self, addr: int) -> None:
        """Match the copy runtime's current device to the peer pointer's device."""
        if self._set_device is None or self._pointer_probe is None:
            return
        probed = self._pointer_probe(addr)
        if probed is None:
            return
        device_id = probed[1]
        if device_id < 0 or device_id == self._runtime_device:
            return
        if self._set_device(device_id) == 0:
            self._runtime_device = device_id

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
                offset = _align_up(offset, _STAGING_ALIGNMENT)
                dst = self.base_addr + offset
                kind = self._copy_kind(
                    _CUDA_MEMCPY_DEVICE_TO_HOST,
                    _CUDA_MEMCPY_HOST_TO_HOST,
                    addr,
                )
                self._align_device(addr)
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
                offset = _align_up(offset, _STAGING_ALIGNMENT)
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
            self._align_device(target_addr)
            self._memcpy(target_addr, host_addr, size, kind)
