"""修复 DSpark-only checkpoint 的 n_predict=0 除零问题。

Preview 的 config 里 num_nextn_predict_layers=0（没有 MTP 层，改由 DSpark 草稿头负责），
而 vllm 的 speculative 校验把 n_predict 取成 0 后做 `num_speculative_tokens % n_predict`
→ ZeroDivisionError。这里把 `is not None` 改成真值判断，0 视为"未设置"。
"""
import py_compile, sys

PATH = "/usr/local/lib/python3.12/dist-packages/vllm/config/speculative.py"
MARK = "_ernie_dspark_zero_predict"

src = open(PATH).read()
if MARK in src:
    print("already patched"); sys.exit(0)

anchor = """                n_predict = getattr(
                    self.draft_model_config.hf_config, "n_predict", None
                )
                if n_predict is not None:"""
if src.count(anchor) != 1:
    print(f"ERROR: anchor {src.count(anchor)} 次"); sys.exit(2)

new = """                n_predict = getattr(
                    self.draft_model_config.hf_config, "n_predict", None
                )
                # %s: 0 表示该 checkpoint 无 MTP 层（DSpark-only），不能参与整除校验
                if n_predict:""" % MARK
src = src.replace(anchor, new, 1)
open(PATH, "w").write(src)
py_compile.compile(PATH, doraise=True)
print("patched + compiled OK")
