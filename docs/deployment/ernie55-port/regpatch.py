"""静态注册 ERNIE 5.5 架构到 fork 的 ModelRegistry（自给自足：先应用兼容垫片）。"""
import re
import sys

BRIDGE = '''# SPDX-License-Identifier: Apache-2.0
"""Bridge so the fork registry can resolve the ERNIE 5.5 plugin model.

Applies the ernie_compat patches first: the plugin model module needs them at
import time (mHC facade / renderers aliases), and the inspection subprocess
does not run the vLLM general-plugin loader.
"""
try:
    import ernie_compat

    ernie_compat.register()
except Exception:  # pragma: no cover
    pass

from vllm_ernie.models.ernie5_5.nvidia.model import Ernie5_5ForCausalLM  # noqa: F401,E402

Ernie5_5MoeMTPModel = None
try:  # MTP class name varies across plugin revisions
    from vllm_ernie.models.ernie5_5.nvidia.model import (  # noqa: F401,E402
        Ernie5_5MoeMTPModel as _MTP,
    )

    Ernie5_5MoeMTPModel = _MTP
except Exception:  # pragma: no cover
    pass
'''

ENTRIES = '''    "Ernie5_5_MoeForCausalLM": ("vllm.models.ernie55_bridge", "Ernie5_5ForCausalLM"),
'''

sp = sys.argv[1] if len(sys.argv) > 1 else "/usr/local/lib/python3.12/dist-packages"
open(f"{sp}/vllm/models/ernie55_bridge.py", "w").write(BRIDGE)
print("wrote bridge")

reg = f"{sp}/vllm/model_executor/models/registry.py"
src = open(reg).read()
if "Ernie5_5_MoeForCausalLM" in src:
    print("registry already patched")
else:
    m = re.search(r"_VLLM_MODELS\s*(?::[^=]+)?=\s*\{\n", src)
    if not m:
        raise SystemExit("cannot find _VLLM_MODELS dict")
    src = src[: m.end()] + ENTRIES + src[m.end() :]
    open(reg, "w").write(src)
    print("registry patched")
