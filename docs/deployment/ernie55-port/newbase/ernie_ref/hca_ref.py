"""Offline checks for one HCA layer on the SM8x path (layer 6).

Verifies the projections / gate / VHA the plugin mixin wires up, and records how
the inverse RoPE is reached: on this path it lives inside the fork's `_o_proj`
(ROCm-derived bf16 branch), which our override calls *after* VHA and adds no
rotation of its own.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29603")

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

LAYER = 6  # HCA layer in the 8-layer slice
HIDDEN = 4096


def ckpt(models: Path, layer: int = LAYER) -> dict[str, torch.Tensor]:
    root = models / "ERNIE-5.5-Slice8"
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in index if k.startswith(f"model.layers.{layer}.") and ".experts." not in k]
    out, cache = {}, {}
    for k in keys:
        shard = index[k]
        if shard not in cache:
            cache[shard] = safe_open(root / shard, framework="pt")
        out[k[len(f"model.layers.{layer}.") :]] = cache[shard].get_tensor(k).float()
    return out


def report(name: str, ref: torch.Tensor, got: torch.Tensor) -> None:
    a, b = ref.float(), got.float().reshape(ref.shape)
    err = (a - b).abs()
    scale = b.abs().max().clamp(min=1e-6)
    print(f"{name:26s} shape={tuple(b.shape)} max|d|={err.max().item():.3e} "
          f"mean|d|={err.mean().item():.3e} rel={(err / scale).max().item():.3e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="/root/Models")
    ap.add_argument("--tokens", type=int, default=8)
    args = ap.parse_args()

    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)
    import vllm.plugins as P

    P.load_general_plugins()
    from vllm.config.vllm import set_current_vllm_config
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.engine.arg_utils import EngineArgs

    cfg = EngineArgs(
        model=str(Path(args.models) / "ERNIE-5.5-Slice8"),
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        max_model_len=2048,
        kv_cache_dtype="fp8",
        block_size=256,
        gpu_memory_utilization=0.3,
    ).create_engine_config()
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method="tcp://127.0.0.1:29603"
    )
    import vllm_ernie.models.ernie5_5.nvidia.attention as A

    T = args.tokens
    with set_current_vllm_config(cfg):
        initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        hca_cls = A.select_ernie5_5_hca_cls("fp8")
        print(f"HCA class: {hca_cls.__name__} (mro: {[c.__name__ for c in hca_cls.__mro__[:4]]})")
        layer = hca_cls(cfg, prefix=f"model.layers.{LAYER}.attn")

    w = ckpt(Path(args.models))
    matched, missing = 0, []
    for name, param in layer.named_parameters():
        key = name.split(f"attn.", 1)[-1] if "attn." in name else name
        tensor = w.get(key)
        if tensor is None:
            missing.append(name)
            continue
        with torch.no_grad():
            param.data.copy_(tensor.to(param.dtype))
        matched += 1
    print(f"weights: matched={matched} unmatched={len(missing)}")
    for n in missing[:6]:
        print(f"  unmatched: {n}")

    torch.manual_seed(0)
    x = torch.randn(T, HIDDEN) * 0.05
    qr = torch.randn(T, 1024) * 0.2

    def take(o):
        return o[0] if isinstance(o, tuple) else o

    for mod_name, ck_name, in_tensor, n_in in (
        ("linear_q_down_proj", "self_attn.linear_q_down_proj.weight", x, HIDDEN),
        ("linear_kv_proj", "self_attn.linear_kv_proj.weight", x, HIDDEN),
    ):
        mod = getattr(layer, mod_name, None)
        if mod is None:
            print(f"{mod_name:26s} MISSING on this class")
            continue
        got = take(mod(in_tensor))
        report(mod_name, in_tensor.float().cpu() @ w[ck_name].t(), got.cpu())

    up = getattr(layer, "linear_q_up_proj", None)
    if up is not None:
        report("linear_q_up_proj", qr.float().cpu() @ w["self_attn.linear_q_up_proj.weight"].t(),
               take(up(qr)).cpu())

    gate = getattr(layer, "gate_proj", None)
    if gate is not None:
        report("gate_proj", qr.float().cpu() @ w["self_attn.gate_proj.weight"].t(),
               take(gate(qr)).cpu())

    if getattr(layer, "vha", None) is not None:
        layer.vha.fold()
        o = torch.randn(T, layer.n_local_heads, layer.head_dim + 0 * T) if False else None
        o = torch.randn(T, layer.n_local_heads, layer.v_head_dim)
        U = w["self_attn.vha_postmix_U"]
        V = w["self_attn.vha_postmix_V"]
        z = torch.einsum("thd,hr->trd", o.float().cpu(), U)
        report("vha", o.float().cpu() + torch.einsum("trd,hr->thd", z, V), layer.vha(o).cpu())

    wo_b = getattr(layer, "o_proj", None)
    if wo_b is not None:
        z = torch.randn(T, layer.n_local_heads * layer.v_head_dim) * 0.1
        report("o_proj (wo_b)", z.float().cpu() @ w["self_attn.o_proj.weight"].t(),
               take(wo_b(z)).cpu())

    print(f"rotary_emb present: {getattr(layer, 'rotary_emb', None) is not None}, "
          f"rope_head_dim={getattr(layer, 'rope_head_dim', None)}")


if __name__ == "__main__":
    main()
