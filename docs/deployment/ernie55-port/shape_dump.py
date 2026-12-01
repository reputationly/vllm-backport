import json
import sys
from safetensors import safe_open

art = sys.argv[1]
idx = json.load(open(f"{art}/model.safetensors.index.json"))["weight_map"]
for k in sorted(idx):
    if k.startswith("model.layers.1.") and ("shared_experts" in k or "gate_up" in k or "down_proj" in k):
        with safe_open(f"{art}/{idx[k]}", framework="pt") as f:
            t = f.get_tensor(k)
        print(f"{k.replace('model.layers.1.block_sparse_moe.','')!s:58s} {tuple(t.shape)}")
