"""把 assigned_physical_gpu_ids 统一成 int（ray 的 NCCL context 用 int 索引）。"""
import sys

sp = sys.argv[1] if len(sys.argv) > 1 else "/usr/local/lib/python3.12/dist-packages"
f = f"{sp}/vllm/v1/executor/ray_executor.py"
src = open(f).read()
old = "                assigned_physical_gpu_ids=sorted(node_physical_gpu_ids[node_id]),"
new = "                assigned_physical_gpu_ids=sorted(int(g) for g in node_physical_gpu_ids[node_id]),"
if new in src:
    print("already patched")
elif old in src:
    open(f, "w").write(src.replace(old, new))
    print("patched int-cast")
else:
    print("ANCHOR NOT FOUND")
