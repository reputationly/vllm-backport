"""Load ct fused expert tensors by direct copy (shapes already match the param)."""
import sys

path = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/model.py"
src = open(path).read()

OLD = """            if name.endswith(("_packed", "_scale", "_zero_point")):
                param = params_dict.get(name)
                if param is not None:
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                continue
"""
NEW = """            if name.endswith(("_packed", "_scale", "_zero_point")):
                param = params_dict.get(name)
                if param is not None:
                    if tuple(param.shape) == tuple(loaded_weight.shape):
                        param.data.copy_(loaded_weight)
                    else:
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        weight_loader(param, loaded_weight, name, None, None, True)
                    loaded_params.add(name)
                continue
"""

if NEW in src:
    print("already patched")
elif OLD in src:
    open(path, "w").write(src.replace(OLD, NEW, 1))
    print("patched direct copy")
else:
    print("ANCHOR NOT FOUND")
    sys.exit(1)
