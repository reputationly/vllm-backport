"""Extend the fused/packed branch to shared_experts as well."""
import sys

path = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/model.py"
src = open(path).read()
OLD = '        if ".experts." in name:\n'
NEW = '        if ".experts." in name or "shared_experts" in name:\n'
n = src.count(OLD)
print("anchor occurrences:", n)
if n != 1:
    print("ABORT: ambiguous anchor")
    sys.exit(1)
open(path, "w").write(src.replace(OLD, NEW, 1))
print("patched shared_experts routing")
