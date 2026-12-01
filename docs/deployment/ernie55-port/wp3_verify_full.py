"""校验全量 W4A16 产物：结构 + 抽样反解误差（对齐源 BF16 权重）。"""

import json
import os
import sys

import torch
from safetensors import safe_open

OUT = "/out/ERNIE-5.5-Flash-Base-W4A16"
SRC = "/root/Models/ERNIE-5.5-Flash-Base-BF16"
GROUP = 64


def unpack_qweight(qw: torch.Tensor, n: int, k: int) -> torch.Tensor:
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    v = qw.t().to(torch.int32).unsqueeze(-1)
    return ((v >> shifts) & 0xF).reshape(n, k)


def unpack_qzeros(qz: torch.Tensor, n: int, kg: int) -> torch.Tensor:
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    v = qz.to(torch.int32).unsqueeze(-1)
    return ((v >> shifts) & 0xF).reshape(kg, n).t()


def main() -> int:
    idx = json.load(open(os.path.join(OUT, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    total = sum(os.path.getsize(os.path.join(OUT, s)) for s in shards)
    cfg = json.load(open(os.path.join(OUT, "config.json")))
    print(f"shards={len(shards)}  total={total/2**30:.1f} GiB  tensors={len(wm)}")
    print("quantization_config:", json.dumps(cfg.get("quantization_config"))[:160])

    packed = [k for k in wm if k.endswith(".weight_packed")]
    print(f"quantized (weight_packed) tensors: {len(packed)}")
    if not packed:
        print("RESULT -> FAIL (no packed tensors)")
        return 1

    # 抽样：取一个专家 w1 的 packed 张量，与源 BF16 对比
    key = "model.layers.1.block_sparse_moe.experts.0.w1.weight_packed"
    if key not in wm:
        key = packed[0]
    stem = key[: -len(".weight_packed")]
    src_key = stem + ".weight"
    src_idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(OUT, wm[key]), framework="pt") as f:
        qw = f.get_tensor(key)
        sc = f.get_tensor(stem + ".weight_scale").float()
        zp = f.get_tensor(stem + ".weight_zero_point")
    with safe_open(os.path.join(SRC, src_idx[src_key]), framework="pt") as f:
        w = f.get_tensor(src_key).float()

    n, k = w.shape
    q = unpack_qweight(qw, n, k).float()
    z = unpack_qzeros(zp, n, k // GROUP).float()
    w_hat = ((q.view(n, -1, GROUP) - z.unsqueeze(-1)) * sc.unsqueeze(-1)).reshape(n, k)
    rel = ((w_hat - w).norm() / w.norm()).item()
    print(f"sample {stem}: qweight{tuple(qw.shape)} scales{tuple(sc.shape)} zp{tuple(zp.shape)}")
    print(f"dequant relative error vs source BF16: {rel:.3%}")
    ok = 0.07 < rel < 0.12 and len(shards) == 128
    print("RESULT ->", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
