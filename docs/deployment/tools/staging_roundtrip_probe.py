# NOTE(2026-12-05): this probe imports the vLLM-side `host_staging` module,
# which has been deleted (the mooncake client stages device buffers itself now).
# Kept only as a historical reference; it will not run against current vLLM.
"""End-to-end staging round trip against the real dummy store, no vLLM."""
import os, torch
from mooncake.store import MooncakeDistributedStore
from mooncake._store import ReplicateConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.host_staging import (
    HostStagingPool,
)

store = MooncakeDistributedStore()
rc = store.setup_dummy(512 << 20, 256 << 20, os.environ.get("MC_CLIENT", "10.0.0.84:50052"))
print("setup_dummy:", rc)

pool = HostStagingPool(store, 64 << 20, from_mem_pool=True)
print("pool ready, base=", hex(pool.base_addr), "cuda registered:", pool._registered_with_cuda if hasattr(pool,'_registered_with_cuda') else "n/a")

dev = torch.arange(4096, dtype=torch.uint8, device="cuda")
src_addr = dev.data_ptr()
size = dev.numel()

# save path
host_addrs = pool.stage_out([[src_addr]], [[size]])
print("stage_out ok ->", hex(host_addrs[0][0]))
res = store.batch_put_from_multi_buffers(["test-key-1"], host_addrs, [[size]], ReplicateConfig())
print("batch_put ->", res)

# load path
dev2 = torch.zeros(size, dtype=torch.uint8, device="cuda")
host2, copies = pool.stage_in([[dev2.data_ptr()]], [[size]])
print("stage_in ok")
res2 = store.batch_get_into_multi_buffers(["test-key-1"], host2, [[size]])
print("batch_get ->", res2)
pool.commit_in(copies)
print("commit_in ok; data matches:", torch.equal(dev, dev2))
