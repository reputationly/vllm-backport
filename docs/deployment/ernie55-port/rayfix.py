"""让 ray 执行器的 local_rank 计算与放置结果自洽（fork bug，与模型无关）。"""
import sys

sp = sys.argv[1] if len(sys.argv) > 1 else "/usr/local/lib/python3.12/dist-packages"
f = f"{sp}/vllm/v1/executor/ray_executor.py"
src = open(f).read()
old = "        for rank, (node_id, _) in enumerate(worker_node_and_physical_gpu_ids):\n            local_rank = node_workers[node_id].index(rank)\n"
new = (
    "        for rank, (node_id, _) in enumerate(worker_node_and_physical_gpu_ids):\n"
    "            # ernie55 patch: derive local_rank from the placement itself so it\n"
    "            # cannot disagree with a separately computed per-node rank list.\n"
    "            _node_ranks = [\n"
    "                r\n"
    "                for r, (nid, _g) in enumerate(worker_node_and_physical_gpu_ids)\n"
    "                if nid == node_id\n"
    "            ]\n"
    "            local_rank = _node_ranks.index(rank)\n"
)
if new in src:
    print("already patched")
elif old in src:
    open(f, "w").write(src.replace(old, new))
    print("patched")
else:
    print("ANCHOR NOT FOUND")
