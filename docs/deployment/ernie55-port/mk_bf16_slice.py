"""Plain BF16 slice (no quantization) for A/B against the W4A16 slice."""

import argparse
import json
import os
import shutil

from safetensors import safe_open
from safetensors.torch import save_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/models/Models/ERNIE-5.5-Flash-Base-BF16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    args = ap.parse_args()

    idx = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))["weight_map"]
    keep = [
        k
        for k in idx
        if (not k.startswith("model.layers.")) or int(k.split(".")[2]) < args.layers
    ]
    os.makedirs(args.out, exist_ok=True)
    out = {}
    for k in keep:
        with safe_open(os.path.join(args.src, idx[k]), framework="pt") as f:
            out[k] = f.get_tensor(k).contiguous()
    shard = "model-00001-of-00001.safetensors"
    save_file(out, os.path.join(args.out, shard), metadata={"format": "pt"})
    json.dump({"metadata": {}, "weight_map": {k: shard for k in out}},
              open(os.path.join(args.out, "model.safetensors.index.json"), "w"))
    cfg = json.load(open(os.path.join(args.src, "config.json")))
    cfg["num_hidden_layers"] = args.layers
    cfg.pop("quantization_config", None)
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        p = os.path.join(args.src, f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(args.out, f))
    print(f"wrote {len(out)} tensors -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
