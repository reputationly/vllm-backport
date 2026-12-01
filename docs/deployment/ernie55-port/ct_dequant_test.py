"""用 compressed-tensors 自己的反量化，检验我们的 packed 布局是否符合它的语义。"""
import json, os, sys
import torch
from safetensors import safe_open

ART = "/models/Models/ERNIE-5.5-Flash-Preview-W4"
SRC = "/models/Models/ERNIE-5.5-Flash-Preview-BF16"
am = json.load(open(os.path.join(ART, "model.safetensors.index.json")))["weight_map"]
sm = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
def get(d, m, k):
    with safe_open(os.path.join(d, m[k]), framework="pt") as f:
        return f.get_tensor(k)

try:
    from compressed_tensors.compressors.quantized_compressors.pack_quantized import PackedQuantizationCompressor
    print("have PackedQuantizationCompressor")
except Exception as e:  # noqa: BLE001
    print("no pack compressor:", type(e).__name__)
try:
    from compressed_tensors.quantization.lifecycle.forward import dequantize
    print("have dequantize")
except Exception as e:  # noqa: BLE001
    print("no dequantize:", type(e).__name__)

# 手动按 ct 语义反解：pack-quantized 的 weight_packed 是 [N, K/8] int32（每 int32 8 个 4bit，低位在前）
base = "model.layers.1.block_sparse_moe.experts.routed_experts.w2"
q = get(ART, am, base + "_weight_packed")     # [E, K/8, N]
s = get(ART, am, base + "_weight_scale")      # [E, K/g, N]
print("packed", tuple(q.shape), "scale", tuple(s.shape))
ref = get(SRC, sm, "model.layers.1.block_sparse_moe.experts.0.w2.weight").float()
print("ref   ", tuple(ref.shape))

e = 0
qe = q[e]                                     # [K/8, N]
# 试 A：把 [K/8, N] 视为 [N, K/8] 转置后解
def unpack_lowfirst(t):
    u = t.contiguous().view(torch.uint8)
    lo = (u & 0x0F).to(torch.int16); hi = ((u >> 4) & 0x0F).to(torch.int16)
    out = torch.empty((u.shape[0], u.shape[1]*2), dtype=torch.int16)
    out[:, 0::2] = lo; out[:, 1::2] = hi
    return out
wA = unpack_lowfirst(qe.T.contiguous()).float()          # [N, K]
se = s[e].T.float()                                      # [N, K/g]
wA = (wA.view(wA.shape[0], -1, 64) * se.unsqueeze(-1)).reshape(wA.shape)
print("A rel_err:", float((wA - ref).norm() / ref.norm()))
