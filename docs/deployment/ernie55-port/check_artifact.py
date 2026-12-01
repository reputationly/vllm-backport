import json
import sys
from safetensors import safe_open

art = sys.argv[1]
idx = json.load(open(f"{art}/model.safetensors.index.json"))["weight_map"]
for k in [k for k in idx if "routed_experts" in k and k.startswith("model.layers.1.")]:
    with safe_open(f"{art}/{idx[k]}", framework="pt") as f:
        t = f.get_tensor(k)
    z = int((t == 0).sum())
    print(f"{k.split('experts.')[-1]:40s} {tuple(t.shape)} {t.dtype} absmax={float(t.abs().max()):.3e} zeros={z}/{t.numel()}")
