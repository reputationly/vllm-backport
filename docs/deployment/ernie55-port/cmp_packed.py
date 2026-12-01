import json
from safetensors import safe_open

def load(d, key):
    idx = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
    with safe_open(f"{d}/{idx[key]}", framework="pt") as f:
        return f.get_tensor(key)

k = "model.layers.1.block_sparse_moe.experts.w13_weight_packed"
a = load("/w4a16/sym4", k)
b = load("/w4a16/flip4", k)
print("shapes", tuple(a.shape), tuple(b.shape))
print("identical:", bool((a == b).all()), "differing elements:", int((a != b).sum()))
