"""A100(sm80) 上把 FP8 的 ue8m0 块 scale 转成 fp32，交给普通 Marlin FP8 路径。

背景：Preview 的 FP8 仓库用 scale_fmt=ue8m0（8-bit 指数），vLLM 检测到后启用 e8m0
内核路径，但该路径在 sm80 上不可用，落到普通 Marlin 时 scale 被当作 fp32 读 → NaN。
这里在 sm<89 时直接把 weight_scale_inv 的参数 dtype 设为 fp32（加载时 torch 会把
float8_e8m0fnu 数值转换成 fp32，即 2**(x-127)），数值等价。
"""
import py_compile, sys

PATH = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/fp8.py"
MARK = "_ernie_e8m0_to_fp32_sm80"

src = open(PATH).read()
if MARK in src:
    print("already patched"); sys.exit(0)

anchor = """                scale_dtype=(torch.float8_e8m0fnu if self.is_scale_e8m0 else None),"""
if src.count(anchor) != 1:
    print(f"ERROR: anchor {src.count(anchor)} 次"); sys.exit(2)

new = """                scale_dtype=(
                    None
                    if (_ERNIE_FORCE_FP32_SCALES and self.is_scale_e8m0)  # """ + MARK + """
                    else (torch.float8_e8m0fnu if self.is_scale_e8m0 else None)
                ),"""
src = src.replace(anchor, new, 1)

# 注入开关：sm < 89 时强制 fp32
hdr_anchor = "logger = init_logger(__name__)"
if src.count(hdr_anchor) != 1:
    print("ERROR: header anchor"); sys.exit(3)
src = src.replace(hdr_anchor, hdr_anchor + '''

def _ernie_force_fp32_scales() -> bool:
    """sm80/86 没有 e8m0 的 Marlin 内核，把 e8m0 scale 转 fp32 用普通路径。"""
    try:
        import torch
        from vllm.platforms import current_platform
        cap = current_platform.get_device_capability()
        return cap is not None and cap.major * 10 + cap.minor < 89
    except Exception:
        return False


_ERNIE_FORCE_FP32_SCALES = _ernie_force_fp32_scales()''', 1)

open(PATH, "w").write(src)
py_compile.compile(PATH, doraise=True)
print("patched + compiled OK")
