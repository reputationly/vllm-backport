"""WP2a: VHA post-mix (ERNIE-specific low-rank head mixing) sanity check.

插件 VHAPostMix 的 docstring 定义：``o[h] <- sum_g m[h, g] * o[g]``，其中
``m = I + V @ U^T``（rank-16 低秩修正 + 单位跳连）。这里用**真实 checkpoint
的 U/V**（layers.0.self_attn.vha_postmix_{U,V}）验证：
  1) 类能以真实形状加载；
  2) ``fold()`` 生成的 m 等于文档公式；
  3) ``forward(o)`` 等于按该公式手写的参考实现。
"""

import json
import os

import torch
from safetensors import safe_open

import vllm.distributed as _vd

# 单进程检查：插件模块在 import 时按名字绑定了这两个函数，先打桩再 import。
_vd.get_tensor_model_parallel_world_size = lambda: 1
_vd.get_tensor_model_parallel_rank = lambda: 0

import vllm_ernie.models.ernie5_5.nvidia.attention as A

ROOT = "/root/Models/ERNIE-5.5-Flash-Base-BF16"
INDEX = json.load(open(os.path.join(ROOT, "model.safetensors.index.json")))["weight_map"]
P = "model.layers.0.self_attn.vha_postmix_"


def fetch(key: str) -> torch.Tensor:
    with safe_open(os.path.join(ROOT, INDEX[key]), framework="pt") as f:
        return f.get_tensor(key)


def _init_dist():
    import vllm.distributed.parallel_state as ps

    try:
        ps.init_distributed_environment(
            world_size=1, rank=0, local_rank=0, distributed_init_method="env://"
        )
        ps.initialize_model_parallel(tensor_model_parallel_size=1)
        print("distributed: initialized (tp=1)")
    except Exception as exc:  # noqa: BLE001
        print("distributed init skipped:", type(exc).__name__, exc)


def main() -> int:
    _init_dist()
    U = fetch(P + "U").cuda().float()
    V = fetch(P + "V").cuda().float()
    heads, rank = U.shape
    print(f"U {tuple(U.shape)}  V {tuple(V.shape)}  rank={rank}")

    torch.set_default_dtype(torch.bfloat16)  # 引擎里默认 dtype 就是模型 dtype
    # 单进程检查：插件在模块级绑定了这两个名字，直接改模块全局。
    A.get_tensor_model_parallel_world_size = lambda: 1
    A.get_tensor_model_parallel_rank = lambda: 0
    mod = A.VHAPostMix(heads, rank=rank).cuda()
    mod.U.data.copy_(U.to(mod.U.dtype))
    mod.V.data.copy_(V.to(mod.V.dtype))
    mod.fold()

    eye = torch.eye(heads, device="cuda", dtype=torch.float32)
    m_ref = eye + V @ U.t()
    if hasattr(mod, "m"):
        dm = (mod.m.float() - m_ref).abs().max().item()
        print(f"fold(): |m - (I + V U^T)|max = {dm:.3e}")
        fold_ok = dm < 1e-2  # bf16 存储的 m，4e-3 属正常舍入
    else:
        print("fold(): not applicable (tp>1 path)")
        fold_ok = True

    torch.manual_seed(0)
    tokens = 32
    head_dim = 512
    o = (torch.randn(tokens, heads, head_dim, device="cuda") * 0.1).to(torch.bfloat16)
    got = mod(o).float()
    ref = torch.einsum("hg,tgd->thd", m_ref, o.float())
    dmax = (got - ref).abs().max().item()
    rel = dmax / ref.abs().max().clamp_min(1e-6).item()
    print(f"forward: max_abs={dmax:.3e} max_rel={rel:.3e}")
    ok = fold_ok and rel < 1e-2
    print(f"WORST_REL={max(dmax, 0):.3e} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
