"""TP4 intra-node collective timing for the ERNIE prefill payloads.

usage: torchrun --nproc-per-node 4 ar_bench.py <tag>
Prints one JSON line per (op, dtype, MiB) from rank 0: median / p90 ms over
20 timed iterations after 5 warmups, and algbw = bytes / median.
Payloads at a 2048-token chunk: VHA z fp32 = 64 MiB (bf16 = 32 MiB),
hidden bf16 = 16 MiB, MoE latent bf16 = 8 MiB, top-k all-gather int32 =
4 MiB per rank.
"""
import json
import os
import sys

import torch
import torch.distributed as dist

TAG = sys.argv[1] if len(sys.argv) > 1 else "default"
dist.init_process_group("nccl")
rank = dist.get_rank()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
CASES = [
    ("all_reduce", torch.float32, 64),
    ("all_reduce", torch.bfloat16, 32),
    ("all_reduce", torch.bfloat16, 16),
    ("all_reduce", torch.bfloat16, 8),
    ("all_gather", torch.int32, 4),
]


def timed(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(20):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        dist.barrier()
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    t = torch.tensor(times, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return sorted(t.tolist())


for op, dtype, mib in CASES:
    n = mib * 2**20 // torch.empty(0, dtype=dtype).element_size()
    x = torch.randn(n, device="cuda").to(dtype) if dtype.is_floating_point else (
        torch.randint(0, 1 << 20, (n,), device="cuda", dtype=dtype))
    if op == "all_reduce":
        fn = lambda: dist.all_reduce(x)  # noqa: E731
    else:
        out = torch.empty(n * dist.get_world_size(), device="cuda", dtype=dtype)
        fn = lambda: dist.all_gather_into_tensor(out, x)  # noqa: E731
    ts = timed(fn)
    med, p90 = ts[len(ts) // 2], ts[int(len(ts) * 0.9)]
    if rank == 0:
        print(json.dumps({"tag": TAG, "op": op, "dtype": str(dtype).split(".")[-1],
                          "MiB": mib, "median_ms": round(med, 3), "p90_ms": round(p90, 3),
                          "algbw_GBps": round(mib * 2**20 / med / 1e6, 2)}), flush=True)
dist.destroy_process_group()
