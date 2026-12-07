"""给 Ernie5_5Config 补 layer_types / compress_rates（新 fork 的 DSV4 attention 需要）。

vllm/models/deepseek_v4/attention.py 读 config.layer_types[layer_id] 与 compress_rates。
ERNIE 的 compress_ratios：>0 是 HCA 层压缩比(128)，<=0 是 DSA 层。
名字必须用 HF 白名单：heavily_compressed_attention / indexed_attention。
"""
import py_compile
import sys

P = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/config.py"
MARK = "_ernie_layer_types_shim"

# 只有当所在 vllm 真的读 config.layer_types 时才打（新 fork 需要，老 fork 不读且 HF 白名单不容这两个名字）
import glob
_attn = "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/attention.py"
_need = False
try:
    _need = "config.layer_types" in open(_attn).read()
except OSError:
    _need = False
if not _need:
    print("skip (this vllm does not read config.layer_types)")
    sys.exit(0)

src = open(P).read()
if MARK in src:
    print("already patched")
    sys.exit(0)

ANCHOR = "        self.hybrid_mla_num_attention_heads = hybrid_mla_num_attention_heads\n"
if ANCHOR not in src:
    print("ERROR: anchor 0 次")
    sys.exit(1)

INJECT = (
    "        # " + MARK + ": 新 fork 的 DSV4 attention 需要 layer_types / compress_rates\n"
    "        _shim_types = []\n"
    "        _shim_rates = {}\n"
    "        for _r in list(self.compress_ratios):\n"
    "            if int(_r) > 0:\n"
    "                _shim_types.append(\"heavily_compressed_attention\")\n"
    "                _shim_rates[\"heavily_compressed_attention\"] = int(_r)\n"
    "            else:\n"
    "                _shim_types.append(\"indexed_attention\")\n"
    "                _shim_rates[\"indexed_attention\"] = 0\n"
    "        self.layer_types = _shim_types\n"
    "        self.compress_rates = _shim_rates\n"
)
src = src.replace(ANCHOR, INJECT + ANCHOR, 1)

DRAFT = "        self.compress_ratios = [max(self.compress_ratios)] * num_layers\n"
if DRAFT in src:
    src = src.replace(
        DRAFT,
        DRAFT
        + "        self.layer_types = [\"heavily_compressed_attention\"] * num_layers  # "
        + MARK
        + "\n        self.compress_rates = {\"heavily_compressed_attention\": 128}\n",
        1,
    )
open(P, "w").write(src)
py_compile.compile(P, doraise=True)
print("patched layer_types shim + compiled OK")
