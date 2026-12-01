"""Drop tensors matching a regex from a safetensors artifact (rewrites affected shards)."""

import json
import os
import re
import sys

from safetensors import safe_open
from safetensors.torch import save_file


def main() -> int:
    art = sys.argv[1]
    pattern = re.compile(sys.argv[2])
    idx = json.load(open(os.path.join(art, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    doomed = [k for k in wm if pattern.search(k)]
    if not doomed:
        print("nothing to drop")
        return 0
    shards = sorted({wm[k] for k in doomed})
    total_dropped = 0
    for sh in shards:
        path = os.path.join(art, sh)
        out = {}
        with safe_open(path, framework="pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if pattern.search(k):
                    total_dropped += 1
                    continue
                out[k] = t
        save_file(out, path, metadata={"format": "pt"})
        for k in list(wm):
            if wm[k] == sh and pattern.search(k):
                del wm[k]
    json.dump(idx, open(os.path.join(art, "model.safetensors.index.json"), "w"))
    print(f"dropped {total_dropped} tensors from {len(shards)} shards")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
