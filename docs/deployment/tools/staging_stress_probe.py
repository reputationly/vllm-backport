# NOTE(2026-12-05): this probe imports the vLLM-side `host_staging` module,
# which has been deleted (the mooncake client stages device buffers itself now).
# Kept only as a historical reference; it will not run against current vLLM.
"""Same stress test, but going through MooncakeStoreService (per-key path)."""
import os, torch
from mooncake.store import MooncakeDistributedStore
from mooncake._store import ReplicateConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.host_staging import HostStagingPool
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import MooncakeStoreService

N_KEYS = int(os.environ.get("N_KEYS", "8")); KEY_MB = int(os.environ.get("KEY_MB", "1"))
store = MooncakeDistributedStore()
assert store.setup_dummy(512 << 20, 256 << 20, os.environ.get("MC_CLIENT", "10.0.0.84:50052")) == 0
pool = HostStagingPool(store, 128 << 20, from_mem_pool=True)
svc = MooncakeStoreService(store, pool)
size = KEY_MB << 20
srcs = [torch.full((size,), i + 1, dtype=torch.uint8, device="cuda") for i in range(N_KEYS)]
keys = [f"bulk2-{i}" for i in range(N_KEYS)]
sizes = [[size] for _ in srcs]
put = svc.put(keys, [[s.data_ptr()] for s in srcs], sizes, ReplicateConfig())
print("put ->", put, flush=True)
dsts = [torch.zeros(size, dtype=torch.uint8, device="cuda") for _ in range(N_KEYS)]
get = svc.get(keys, [[d.data_ptr()] for d in dsts], sizes)
print("get ->", get, flush=True)
print("all match:", all(torch.equal(s, d) for s, d in zip(srcs, dsts)), flush=True)
