"""Print at the top of load_ernie5_5_weights to confirm it runs."""
import re
import sys

path = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/model.py"
src = open(path).read()
if "[ernie-probe]" in src:
    print("already")
    raise SystemExit(0)
m = re.search(r"(def load_ernie5_5_weights\([^)]*\)[^:]*:\n)", src, re.S)
if not m:
    print("ANCHOR NOT FOUND")
    raise SystemExit(1)
ins = '    print("[ernie-probe] load_ernie5_5_weights entered", flush=True)\n'
src = src[: m.end()] + ins + src[m.end():]
open(path, "w").write(src)
print("instrumented")
