"""删除 patch_aux_pp2 注入的坏行（它插进了多行类声明中间导致语法错误）。"""
import py_compile, sys
P = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/model.py"
src = open(P).read()
lines = src.splitlines(keepends=True)
out = [l for l in lines if "_ernie_aux_pp_support2" not in l]
if len(out) == len(lines):
    print("no bad line"); sys.exit(0)
open(P, "w").write("".join(out))
py_compile.compile(P, doraise=True)
print(f"removed {len(lines)-len(out)} bad line(s); compiled OK")
