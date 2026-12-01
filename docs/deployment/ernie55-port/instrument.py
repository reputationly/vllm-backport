"""Add a debug counter to the fused-expert branch of the plugin loader."""
import sys

path = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/model.py"
src = open(path).read()
OLD = """            if name.endswith(("_packed", "_scale", "_zero_point")):
                param = params_dict.get(name)"""
NEW = """            if name.endswith(("_packed", "_scale", "_zero_point")):
                param = params_dict.get(name)
                globals().setdefault("_ERNIE_HITS", [0, 0])
                if name.endswith("_packed"):
                    _ERNIE_HITS[0] += 1
                    if param is not None:
                        _ERNIE_HITS[1] += 1
                    if _ERNIE_HITS[0] % 500 == 1:
                        print(f"[ernie] fused-pair hits={_ERNIE_HITS[0]} with_param={_ERNIE_HITS[1]} "
                              f"last={name} param={None if param is None else tuple(param.shape)}",
                              flush=True)"""
if NEW in src:
    print("already instrumented")
elif OLD in src:
    open(path, "w").write(src.replace(OLD, NEW, 1))
    print("instrumented")
else:
    print("ANCHOR NOT FOUND")
    sys.exit(1)
