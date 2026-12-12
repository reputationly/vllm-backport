import os, time, datetime, torch, torch.distributed as dist
dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90))
r = dist.get_rank(); torch.cuda.set_device(0)
x = torch.ones(64 * 1024 * 1024, device="cuda")  # 256 MiB fp32
for _ in range(2): dist.all_reduce(x)
torch.cuda.synchronize(); t = time.time()
for _ in range(5): dist.all_reduce(x)
torch.cuda.synchronize(); dt = (time.time() - t) / 5
print(f"rank{r} OK allreduce 256MiB avg {dt*1000:.1f} ms, busbw {2*256/1024/dt:.2f} GB/s, value {x[0].item()}", flush=True)
dist.destroy_process_group()
