"""Make `vllm_ernie.register()` apply the rc5_native runtime patches."""

import sys

path = sys.argv[1]
src = open(path).read()
anchor = "    ernie5_5.register()\n"
hook = "    from . import rc5_native as _rc5_native\n    _rc5_native.apply()\n"
if "_rc5_native.apply()" not in src:
    assert anchor in src, f"anchor not found in {path}"
    open(path, "w").write(src.replace(anchor, anchor + hook, 1))
print("rc5_native hook installed")
