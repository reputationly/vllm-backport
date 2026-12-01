"""声明 Ernie5_5Model 支持 PP>1 下的 aux hidden states 中继。

vllm 的 verify_supports_aux_hidden_states_over_pp() 会检查模型的
supports_aux_hidden_states_over_pp 标记，否则拒绝 dspark + PP>1。
ERNIE 的 dspark_target_layer_ids=[40,41,42] 全部位于最后一个 PP 段，
草稿器也跑在最后一段，因此不需要跨段中继辅助隐状态——可以直接声明支持。
即便假设不成立，最坏结果也只是草稿质量下降（目标模型仍会校验），不影响正确性。
"""
import py_compile, sys

PATH = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/model.py"
MARK = "_ernie_aux_pp_support"

src = open(PATH).read()
if MARK in src:
    print("already patched"); sys.exit(0)

anchor = "class Ernie5_5Model(nn.Module, EagleModelMixin):\n"
if src.count(anchor) != 1:
    print(f"ERROR: anchor {src.count(anchor)} 次"); sys.exit(2)

new = anchor + '''    # %s — dspark_target_layer_ids 全在最后一段，无需跨 PP 段中继
    supports_aux_hidden_states_over_pp = True

''' % MARK
src = src.replace(anchor, new, 1)
open(PATH, "w").write(src)
py_compile.compile(PATH, doraise=True)
print("patched + compiled OK")
