import json, os, sys
d = sys.argv[1]
p = os.path.join(d, "model.safetensors.index.json")
info = json.load(open(p))
wm = {k: os.path.basename(v) for k, v in info["weight_map"].items()}
info["weight_map"] = wm
json.dump(info, open(p, "w"))
files = sorted(set(wm.values()))
missing = [f for f in files if not os.path.exists(os.path.join(d, f))]
print(f"index fixed: {len(wm)} tensors, {len(files)} files, missing={len(missing)}")
