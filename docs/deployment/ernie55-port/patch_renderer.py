"""给插件 renderer 补上 _render_with_timeout（vLLM 0.32 基类有，本 fork 没有）。"""
import py_compile
import re
import sys

PATH = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/renderer.py"
MARK = "_ernie_render_timeout_shim"

SHIM = '''    async def _render_with_timeout(self, coro, timeout: float = 600.0):
        """# %s
        vLLM 0.32 的基类 renderer 提供该方法，本 fork 的 HfRenderer 没有，
        调用 render_messages_async 时会 AttributeError。这里补齐。
        """
        import asyncio

        return await asyncio.wait_for(coro, timeout=timeout)

''' % MARK

src = open(PATH).read()
if MARK in src:
    print("already patched")
    sys.exit(0)

anchor = "    def _render_ids(\n"
if src.count(anchor) != 1:
    print(f"ERROR: anchor 出现 {src.count(anchor)} 次，放弃")
    sys.exit(2)

src = src.replace(anchor, SHIM + anchor, 1)
open(PATH, "w").write(src)
py_compile.compile(PATH, doraise=True)
print("patched + compiled OK")

import importlib.util
spec = importlib.util.spec_from_file_location("_r", PATH)
m = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m)
except Exception as e:  # noqa: BLE001
    print("import warning:", type(e).__name__, str(e)[:100])
cls = getattr(m, "Ernie5_5Renderer", None)
print("has _render_with_timeout:", hasattr(cls, "_render_with_timeout") if cls else "no class")
