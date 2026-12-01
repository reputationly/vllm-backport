"""Make the ERNIE plugin loader skip tensors the model does not define.

The loader currently rewrites every unknown name to `<head>.base_layer.<leaf>`
and then indexes params_dict, which raises KeyError. Real runs need to ignore
tensors that the built model does not define (upstream vLLM behaviour).
"""

import sys

path = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/model.py"
src = open(path).read()

OLD = """        if name not in params_dict:
            head, _, leaf = name.rpartition(".")
            name = f"{head}.base_layer.{leaf}"
        param = params_dict[name]
"""
NEW = """        if name not in params_dict:
            head, _, leaf = name.rpartition(".")
            alt = f"{head}.base_layer.{leaf}"
            if alt not in params_dict:
                # Tensor the built model does not define (e.g. tensors of a
                # backend we replaced). Skip it instead of raising.
                continue
            name = alt
        param = params_dict[name]
"""

if NEW in src:
    print("already patched")
elif OLD in src:
    open(path, "w").write(src.replace(OLD, NEW))
    print("patched skip-unknown-weights")
else:
    print("ANCHOR NOT FOUND")
    sys.exit(1)
