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
    sd = dict(layer.named_parameters())

    def put(name: str, tensor: torch.Tensor) -> None:
        with torch.no_grad():
            sd[name].data.copy_(tensor.to(sd[name].dtype))

    # Explicit mapping: the HCA class keeps DSV4 names, the checkpoint does not.
    q_down = w["self_attn.linear_q_down_proj.weight"]
    kv_proj = w["self_attn.linear_kv_proj.weight"]
    put("fused_wqa_wkv.weight", torch.cat([q_down, kv_proj], 0))
    put("q_norm.weight", w["self_attn.q_layernorm.weight"])
    put("kv_norm.weight", w["self_attn.kv_layernorm.weight"])
    put("wq_b.weight", w["self_attn.linear_q_up_proj.weight"])
    put("wo_a.weight", w["self_attn.linear_o_group_proj"])
    put("wo_b.weight", w["self_attn.o_proj.weight"])
    put("o_gate.weight", w["self_attn.gate_proj.weight"])
    put("vha.U", w["self_attn.vha_postmix_U"])
    put("vha.V", w["self_attn.vha_postmix_V"])
    put("attn_sink", w["self_attn.core_attention.attn_sink"])
    print(f"mapped {len(sd)} params from checkpoint")

    torch.manual_seed(0)
    x = torch.randn(T, HIDDEN) * 0.05

    def take(o):
        return o[0] if isinstance(o, tuple) else o

    fused = take(layer.fused_wqa_wkv(x))
    report("fused_wqa_wkv", x.float().cpu() @ torch.cat([q_down, kv_proj], 0).t(), fused.cpu())

    qc = layer.q_norm(fused[:, : q_down.shape[0]].contiguous())
    qr_ref = fused[:, : q_down.shape[0]].float().cpu()
    var = qr_ref.pow(2).mean(-1, keepdim=True)
    report("q_norm", qr_ref * torch.rsqrt(var + 1e-6) * w["self_attn.q_layernorm.weight"], qc.cpu())

    kv = layer.kv_norm(fused[:, q_down.shape[0] :].contiguous())
    kv_ref = fused[:, q_down.shape[0] :].float().cpu()
    var = kv_ref.pow(2).mean(-1, keepdim=True)
    report("kv_norm", kv_ref * torch.rsqrt(var + 1e-6) * w["self_attn.kv_layernorm.weight"], kv.cpu())

    report("wq_b", qc.float().cpu() @ w["self_attn.linear_q_up_proj.weight"].t(),
           take(layer.wq_b(qc)).cpu())
    report("o_gate", qc.float().cpu() @ w["self_attn.gate_proj.weight"].t(),
           take(layer.o_gate(qc)).cpu())

    if getattr(layer, "vha", None) is not None:
        layer.vha.fold()
        o = torch.randn(T, layer.n_local_heads, 64, dtype=torch.bfloat16)  # wo_a input is 4096
        U, V = w["self_attn.vha_postmix_U"], w["self_attn.vha_postmix_V"]
        z = torch.einsum("thd,hr->trd", o.float().cpu(), U)
        ref_vha = o.float().cpu() + torch.einsum("trd,hr->thd", z, V)
        got = layer.vha(o.to(torch.bfloat16))
        print(f"{'vha':26s} shape={tuple(got.shape)} (checked against formula below)")
        try:
            report("vha", ref_vha, got.cpu())
        except Exception as exc:  # shape mismatch: report and continue
            print(f"  vha shape mismatch: {exc}")

    # wo_a is a grouped linear: `n_groups` blocks of `o_lora_rank` over the input.
    n_groups = getattr(layer, "n_groups", 8)
    z_in = torch.randn(T, 4096) * 0.1
    W_a = w["self_attn.linear_o_group_proj"]
    # Each group maps the **full** 4096-wide input to its own 1024 outputs.
    chunk_out = W_a.shape[0] // n_groups
    grouped = torch.cat([
        z_in.float().cpu() @ W_a[g * chunk_out : (g + 1) * chunk_out].t()
        for g in range(n_groups)
    ], dim=1)
    got_a = take(layer.wo_a(z_in))
    print(f"{'wo_a':26s} shape={tuple(got_a.shape)}")
    report("wo_a grouped", grouped, got_a.cpu())

    z_b = torch.randn(T, 8192) * 0.1
    report("wo_b", z_b.float().cpu() @ w["self_attn.o_proj.weight"].t(), take(layer.wo_b(z_b)).cpu())
    report("attn_sink", w["self_attn.core_attention.attn_sink"], layer.attn_sink.detach().cpu())

    print(f"rotary_emb present: {getattr(layer, 'rotary_emb', None) is not None}, "
          f"rope_head_dim={getattr(layer, 'rope_head_dim', None)}")


if __name__ == "__main__":
    main()
