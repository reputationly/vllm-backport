"""从 43 层 checkpoint 抽前 8 层，产出切片产物（BF16 原样复制，vocab/tokenizer 不动）。"""
import json, os, shutil, sys
from safetensors import safe_open
from safetensors.torch import save_file

SRC = "/m/ERNIE-5.5-Flash-Preview-BF16"
OUT = "/m/ERNIE-5.5-Slice8"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]

def fetch(k):
    with safe_open(os.path.join(SRC, idx[k]), framework="pt") as f:
        return f.get_tensor(k)

os.makedirs(OUT, exist_ok=True)
wm, buf, shard, total = {}, {}, 0, 0

def flush():
    global buf, shard, total
    if not buf: return
    fn = f"model-{shard:05d}.safetensors"
    save_file(buf, os.path.join(OUT, fn), metadata={"format": "pt"})
    for k in buf: wm[k] = fn
    total += sum(t.numel() * t.element_size() for t in buf.values())
    print(f"  shard {shard}: {len(buf)} tensors, {total/2**30:.1f} GiB", flush=True)
    buf, shard = {}, shard + 1

def put(k, v):
    buf[k] = v
    if len(buf) >= 24: flush()

# 顶层：embed/norm/lm_head/mhc_contract/multimax（跳过 model.mtp.*，DSpark 不在切片里）
tops = [k for k in idx if not k.startswith("model.layers.") and not k.startswith("model.mtp.")]
for k in tops: put(k, fetch(k).contiguous())
print(f"tops: {len(tops)}", flush=True)

for layer in range(N):
    pref = f"model.layers.{layer}."
    keys = [k for k in idx if k.startswith(pref)]
    for k in keys: put(k, fetch(k).contiguous())
    flush()
    print(f"layer {layer}: {len(keys)} tensors", flush=True)

json.dump({"metadata": {"total_size": total}, "weight_map": wm},
          open(os.path.join(OUT, "model.safetensors.index.json"), "w"))
cfg = json.load(open(os.path.join(SRC, "config.json")))
cfg["num_hidden_layers"] = N
cfg["compress_ratios"] = cfg["compress_ratios"][:N]
cfg["num_nextn_predict_layers"] = 0
json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=1)
for f in os.listdir(SRC):
    if f.endswith(".py") or f in ("tokenizer.json", "tokenizer_config.json",
                                  "generation_config.json", "configuration.json"):
        shutil.copy(os.path.join(SRC, f), os.path.join(OUT, f))
print(f"DONE: {len(wm)} tensors, {total/2**30:.1f} GiB")
