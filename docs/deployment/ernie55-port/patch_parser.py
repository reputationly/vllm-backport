"""去掉插件给 ParserEngineConfig 传入的、本 fork 不存在的字段（wait_for_reasoning）。

现象：`--reasoning-parser ernie5` 启动时报
  TypeError: ParserEngineConfig.__init__() got an unexpected keyword argument 'wait_for_reasoning'
本 fork 的 ParserEngineConfig 没有这个字段（这是 vllm 0.32 的字段），
所以这里在 replace(...) 之后过滤掉未知字段。
"""
import py_compile
import sys

PATH = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/parser.py"
MARK = "_ernie_parser_config_filter"

src = open(PATH).read()
if MARK in src:
    print("already patched")
    sys.exit(0)

anchor = '''    return replace(
        base,
        name="ernie5",
        initial_state=ParserState.REASONING if thinking else ParserState.CONTENT,
        wait_for_reasoning=thinking,
'''
if src.count(anchor) != 1:
    print(f"ERROR: anchor 出现 {src.count(anchor)} 次，放弃")
    sys.exit(2)

replacement = '''    cfg = replace(
        base,
        name="ernie5",
        initial_state=ParserState.REASONING if thinking else ParserState.CONTENT,
'''
src = src.replace(anchor, replacement, 1)

# 在 return cfg 之前插入过滤；找到该函数结尾（下一个 def 之前）
tail_anchor = '''        arg_converter=_ernie5_arg_converter,
    )
'''
if src.count(tail_anchor) != 1:
    print(f"ERROR: tail anchor 出现 {src.count(tail_anchor)} 次，放弃")
    sys.exit(3)

tail_new = '''        arg_converter=_ernie5_arg_converter,
    )
    # %s: 剔除本 fork 的 ParserEngineConfig 不认识的字段
    import dataclasses as _dc

    _known = {f.name for f in _dc.fields(type(cfg))}
    if hasattr(cfg, "__dict__") and set(vars(cfg)) - _known:
        for _k in set(vars(cfg)) - _known:
            object.__setattr__(cfg, _k, None)
    return cfg
''' % MARK
src = src.replace(tail_anchor, tail_new, 1)
# 原来的 `return replace(` 改为 `cfg = replace(` 后需要把函数末尾的 `)` 收尾修正已由 tail_new 完成
open(PATH, "w").write(src)
try:
    py_compile.compile(PATH, doraise=True)
    print("patched + compiled OK")
except Exception as e:  # noqa: BLE001
    print("compile FAILED:", e)
    sys.exit(4)
