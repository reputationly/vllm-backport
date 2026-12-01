"""Let ct-style fused expert tensors bypass the per-expert mapping branch."""

import sys

path = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/model.py"
src = open(path).read()

OLD = """        if ".experts." in name:
            if mxfp4_experts:
"""
NEW = """        if ".experts." in name:
            # compressed-tensors fused expert tensors are registered under these
            # exact names; the per-expert `expert_mapping` below cannot match them.
            if name.endswith(("_packed", "_scale", "_zero_point")):
                param = params_dict.get(name)
                if param is not None:
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                continue
            if mxfp4_experts:
"""

if NEW in src:
    print("already patched")
elif OLD in src:
    open(path, "w").write(src.replace(OLD, NEW, 1))
    print("patched fused-expert direct load")
else:
    print("ANCHOR NOT FOUND")
    sys.exit(1)
