"""把试点产物缺少的非层张量（model.mhc_contract.*、model.lm_head.multimax_*、lm_head.weight 等）补进来。"""
import json, os, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = "/models/Models/ERNIE-5.5-Flash-Preview-BF16"
idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
WANT_PREFIX = ("model.mhc_contract.", "model.lm_head.", "lm_head.", "model.embed_tokens.",
               "model.norm.")

def fetch(k):
    with safe_open(os.path.join(SRC, idx[k]), framework="pt") as f:
        return f.get_tensor(k)

for out in sys.argv[1:]:
    ip = os.path.join(out, "model.safetensors.index.json")
    info = json.load(open(ip))
    wm = info["weight_map"]
    add = {}
    for k in idx:
        if k.startswith("model.layers.") or k.startswith("model.mtp."):
            continue
        if k in wm:
            continue
        if k.startswith(WANT_PREFIX):
            add[k] = fetch(k).contiguous()
    if not add:
        print(f"{out}: nothing to add"); continue
    fn = "model-09999-of-00003.safetensors"
    save_file(add, os.path.join(out, fn), metadata={"format": "pt"})
    for k in add:
        wm[k] = fn
    json.dump(info, open(ip, "w"))
    print(f"{out}: +{len(add)} tensors -> {fn}: {sorted(add)[:4]}")
