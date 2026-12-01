"""Add DSA-layer norm aliases (q_a_layernorm -> q_layernorm) so the mapper hits attn.q_norm."""
import json
import os
import re
from safetensors import safe_open
from safetensors.torch import save_file

art = "/w4a16/full43v2"
idxp = os.path.join(art, "model.safetensors.index.json")
idx = json.load(open(idxp))
wm = idx["weight_map"]

ALIAS = {
    ".self_attn.q_a_layernorm.": ".self_attn.q_layernorm.",
    ".self_attn.kv_a_layernorm.": ".self_attn.kv_layernorm.",
}
out = {}
for k in list(wm):
    for a, b in ALIAS.items():
        if a in k:
            new = k.replace(a, b)
            if new in wm:
                continue
            with safe_open(os.path.join(art, wm[k]), framework="pt") as f:
                out[new] = f.get_tensor(k).clone()
            break

if not out:
    print("nothing to alias")
    raise SystemExit(0)

fn = "model-09999-of-00046.safetensors"
save_file(out, os.path.join(art, fn), metadata={"format": "pt"})
for k in out:
    wm[k] = fn
json.dump(idx, open(idxp, "w"))
print(f"added {len(out)} alias tensors -> {fn}")
print("sample:", list(out)[:4])
