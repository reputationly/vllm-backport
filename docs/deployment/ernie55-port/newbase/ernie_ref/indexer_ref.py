"""Offline checks for the DSA lightning indexer.

The indexer's own op needs an engine forward context, so this script verifies the
pieces that decide *which* tokens are selected, without the scheduler:

1. the projection / norm stack against fp32 from the checkpoint;
2. the Hadamard transform is orthonormal (so it cannot change fp32 logits);
3. how much FP8 ue8m0 quantization moves the top-k (Jaccard, fp32 vs quantized).

A wrong selection would still show up end-to-end in M3-e, but these three checks
localise it before that.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29602")

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

LAYER = 7
HEAD_DIM = 128
N_HEAD = 64
ROPE_DIM = 64
QUANT_BLOCK = 128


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


def neox_rope(t: torch.Tensor, positions: torch.Tensor, theta: float = 8e6) -> torch.Tensor:
    dim = t.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    ang = positions.float()[:, None] * inv[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = t[..., 0::2], t[..., 1::2]
    out = torch.empty_like(t)
    out[..., 0::2] = x1 * cos[:, None, :] - x2 * sin[:, None, :]
    out[..., 1::2] = x2 * cos[:, None, :] + x1 * sin[:, None, :]
    return out


def report(name: str, ref: torch.Tensor, got: torch.Tensor) -> None:
    a, b = ref.float(), got.float().reshape(ref.shape)
    err = (a - b).abs()
    scale = b.abs().max().clamp(min=1e-6)
    print(f"{name:22s} shape={tuple(b.shape)} max|d|={err.max().item():.3e} "
          f"mean|d|={err.mean().item():.3e} rel={(err.max()/scale).item():.3e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="/root/Models")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--window", type=int, default=128)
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
        kv_cache_dtype_skip_layers=[str(LAYER)],
        block_size=256,
        gpu_memory_utilization=0.3,
    ).create_engine_config()
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method="tcp://127.0.0.1:29602"
    )
    import vllm_ernie.models.ernie5_5.nvidia.model as M
    from vllm_ernie.models.ernie5_5.nvidia.attention import hadamard_rows

    T = args.tokens
    width = args.topk + args.window
    with set_current_vllm_config(cfg):
        initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        layer = M.Ernie5_5DSAAttention(
            cfg,
            prefix=f"model.layers.{LAYER}.attn",
            topk_indices_buffer=torch.zeros(4096, width, dtype=torch.int32),
            swa_topk_buffer=torch.zeros(4096, width, dtype=torch.int32),
        )

    w = ckpt(Path(args.models))
    sd = dict(layer.named_parameters())

    def put(name: str, tensor: torch.Tensor) -> None:
        with torch.no_grad():
            sd[name].data.copy_(tensor.to(sd[name].dtype))

    Wq = w["self_attn.core_attention.indexer.wq_b.weight"]
    Wk = w["self_attn.core_attention.indexer.wk.weight"]
    Ww = w["self_attn.core_attention.indexer.weights_proj.weight"]
    kn, kb = (w["self_attn.core_attention.indexer.k_norm.weight"],
              w["self_attn.core_attention.indexer.k_norm.bias"])
    put("indexer.wq_b.weight", Wq)
    put("indexer.wk_weights_proj.weight", torch.cat([Wk, Ww], 0))
    put("indexer.k_norm.weight", kn)
    put("indexer.k_norm.bias", kb)

    torch.manual_seed(0)
    x = torch.randn(T, 4096) * 0.05
    qr = torch.randn(T, 1024) * 0.2
    pos = torch.arange(T, dtype=torch.long)

    with torch.no_grad():
        q = layer.indexer.wq_b(qr)
        q = (q[0] if isinstance(q, tuple) else q).view(T, N_HEAD, HEAD_DIM)
        kw = layer.indexer.wk_weights_proj(x)
        kw = (kw[0] if isinstance(kw, tuple) else kw)
        k_raw, weights = kw.split([HEAD_DIM, N_HEAD], dim=-1)
        k_mod = layer.indexer.k_norm(k_raw)

    report("indexer.wq_b", qr.float().cpu() @ Wq.t(), q.cpu())
    report("indexer.wk+weights", x.float().cpu() @ torch.cat([Wk, Ww], 0).t(), kw.cpu())
    kr = k_raw.float().cpu()
    mu = kr.mean(-1, keepdim=True)
    var = kr.var(-1, unbiased=False, keepdim=True)
    ref_norm = (kr - mu) / torch.sqrt(var + 1e-6) * kn + kb
    report("indexer.k_norm", ref_norm, k_mod.cpu())

    # 2) Hadamard orthonormality: H H^T = I, so it cannot move fp32 logits.
    probe = torch.randn(4, HEAD_DIM)
    h = hadamard_rows(probe)
    hc, pc = h.float().cpu(), probe.float().cpu()
    # Orthogonal iff it preserves every inner product, which is what makes the
    # logits (and hence the selection) invariant.
    keep = (hc @ hc.t()) - (pc @ pc.t())
    print(f"hadamard: ||Hx||/||x|| max dev="
          f"{(hc.norm(dim=-1) / pc.norm(dim=-1) - 1).abs().max().item():.3e} "
          f"max|inner-product drift|={(keep.abs().max() / (pc @ pc.t()).abs().max()).max().item():.3e}")

    # 3) FP8 ue8m0 quantization effect on the top-k.
    # Keep the reference tensors on the device (hadamard/FP8 quant are CUDA ops)
    # and only move the finished logits to CPU for the top-k comparison.
    q_full = torch.cat([neox_rope(q[..., :ROPE_DIM], pos), q[..., ROPE_DIM:]], -1)
    k_full = torch.cat(
        [neox_rope(k_mod[:, None, :ROPE_DIM], pos)[:, 0], k_mod[:, ROPE_DIM:]], -1
    )
    logits = torch.einsum(
        "tsh,th->ts",
        torch.einsum("thd,sd->tsh", q_full.float(), k_full.float()),
        weights.float(),
    ).cpu()

    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    with torch.no_grad():
        q_h = hadamard_rows(q_full.reshape(-1, HEAD_DIM))
        k_h = hadamard_rows(k_full)
        q8, qs = per_token_group_quant_fp8(q_h, QUANT_BLOCK, column_major_scales=False, use_ue8m0=True)
        k8, ks = per_token_group_quant_fp8(k_h, QUANT_BLOCK, column_major_scales=False, use_ue8m0=True)
        q_deq = q8.to(torch.float32) * qs.float().repeat_interleave(QUANT_BLOCK, dim=-1)
        k_deq = k8.to(torch.float32) * ks.float().repeat_interleave(QUANT_BLOCK, dim=-1)
    logits_q = torch.einsum(
        "tsh,th->ts",
        torch.einsum("thd,sd->tsh", q_deq.view(T, N_HEAD, HEAD_DIM), k_deq),
        weights.float(),
    ).cpu()

    jac = []
    for t in range(T):
        hi = t - args.window + 1
        if hi <= 1:
            continue
        n = min(args.topk, hi)
        a = torch.topk(logits[t, :hi], k=n).indices
        b = torch.topk(logits_q[t, :hi], k=n).indices
        inter = torch.isin(a, b).sum().item()
        jac.append(inter / (2 * n - inter))
    j = torch.tensor(jac, dtype=torch.float32)
    print(f"fp32 vs fp8 top-{args.topk} jaccard over {len(jac)} tokens: "
          f"mean={j.mean().item():.4f} min={j.min().item():.4f} p10={j.quantile(0.1).item():.4f}")
    peak = logits.abs().max().item()
    print(f"logit scale={peak:.3f}  fp8 logit max|d|={(logits_q - logits).abs().max().item():.3e}")


if __name__ == "__main__":
    main()
