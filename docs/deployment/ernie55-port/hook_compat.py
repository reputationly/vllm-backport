"""把 rc5_compat 挂到插件 register() 里（包完全加载后再打补丁，避免循环 import）。"""
P = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/__init__.py"
src = open(P).read()
HOOK = "    from . import rc5_compat as _rc5  # noqa: F401  (import 即打补丁)"
if "rc5_compat" in src:
    print("already hooked")
    raise SystemExit(0)
anchor = "    ernie5_5.register()\n"
if anchor not in src:
    print("ERROR: anchor 0 次")
    raise SystemExit(1)
src = src.replace(anchor, anchor + HOOK + "\n", 1)
open(P, "w").write(src)
print("hooked rc5_compat into register()")
