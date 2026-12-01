"""给插件 mapper 补 DSA 层的 norm 改名（q_a_layernorm -> attn.q_norm 等）。

现象：DSA 层（compress_ratios<=0）checkpoint 里叫 self_attn.q_a_layernorm /
kv_a_layernorm，但模型参数是 attn.q_norm / attn.kv_norm，插件只映射了
q_layernorm -> q_norm（HCA 用法），导致 DSA 层 norm 永远不加载 →
"Following weights were not initialized"。
"""
import py_compile
import sys

PATH = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/model.py"
MARK = "_ernie_dsa_norm_alias"

NEW = '''        # %s: DSA 层的 norm 命名（MLA 风格）
        ".self_attn.q_a_layernorm.": ".attn.q_norm.",
        ".self_attn.kv_a_layernorm.": ".attn.kv_norm.",
''' % MARK

src = open(PATH).read()
if MARK in src:
    print("already patched")
    sys.exit(0)

anchor = '        ".self_attn.kv_layernorm.": ".attn.kv_norm.",\n'
if src.count(anchor) != 1:
    print(f"ERROR: anchor 出现 {src.count(anchor)} 次，放弃")
    sys.exit(2)

src = src.replace(anchor, anchor + NEW, 1)
open(PATH, "w").write(src)
py_compile.compile(PATH, doraise=True)
print("patched + compiled OK")
