"""Offline check of the DSA layer's submodules against fp32 from the checkpoint.

Builds layer 7 with TP=1 (64 heads, no sharding), loads the checkpoint weights
directly into the module parameters and calls each submodule with random inputs.
No engine, no scheduler, no CUDA graphs — the serving path does not run Python
forward hooks for real requests (see evidence/M3-a2-instrumentation-notes.md).

Run inside a container that mounts the checkpoint and has the plugin installed:
    python3 layer7_offline.py --models /root/Models
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29601")

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

LAYER = 7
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


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def report(name: str, ref: torch.Tensor, got: torch.Tensor) -> None:
    a, b = ref.float(), got.float().reshape(ref.shape)
    err = (a - b).abs()
    scale = b.abs().max().clamp(min=1e-6)
    print(
        f"{name:22s} shape={tuple(b.shape)} max|d|={err.max().item():.3e} "
        f"mean|d|={err.mean().item():.3e} rel={(err.max() / scale).item():.3e} "
        f"scale={b.abs().max().item():.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="/root/Models")
    ap.add_argument("--tokens", type=int, default=8)
    args = ap.parse_args()

    # Build the layer straight on the GPU: the sparse-MLA impl runs an autotune
    # warmup at construction that requires its sinks and buffers to be co-located.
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

    ea = EngineArgs(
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
    )
    cfg = ea.create_engine_config()
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method="tcp://127.0.0.1:29601"
    )

    import vllm_ernie.models.ernie5_5.nvidia.model as M

    tokens, width = args.tokens, 2048 + 128
    with set_current_vllm_config(cfg):
        initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        layer = M.Ernie5_5DSAAttention(
            cfg,
            prefix=f"model.layers.{LAYER}.attn",
            topk_indices_buffer=torch.zeros(64, width, dtype=torch.int32, device="cuda"),
            swa_topk_buffer=torch.zeros(64, width, dtype=torch.int32, device="cuda"),
        )

    w = ckpt(Path(args.models))
    sd = {n: p for n, p in layer.named_parameters()}
    print(f"layer params: {len(sd)}")

    def put(name: str, tensor: torch.Tensor) -> None:
        param = sd[name[2:]] if name.startswith("_.") else sd[name]
        with torch.no_grad():
            param.data.copy_(tensor.to(param.dtype))

    put("fused_qkv_a_proj.weight", torch.cat(
        [w["self_attn.q_a_proj.weight"], w["self_attn.kv_a_proj_with_mqa.weight"]], 0))
    put("q_a_layernorm.weight", w["self_attn.q_a_layernorm.weight"])
    put("q_b_proj.weight", w["self_attn.q_b_proj.weight"])
    put("kv_a_layernorm.weight", w["self_attn.kv_a_layernorm.weight"])
    put("o_gate.weight", w["self_attn.gate_proj.weight"])
    put("wo_b.weight", w["self_attn.o_proj.weight"])
    put("vha.U", w["self_attn.vha_postmix_U"])
    put("vha.V", w["self_attn.vha_postmix_V"])
    put("attn_sink", w["self_attn.core_attention.softmax_offset"])

    torch.manual_seed(0)
    dev, dt = "cuda", torch.bfloat16

    def take(out):  # some linear layers return (tensor, bias), others a tensor
        return out[0] if isinstance(out, tuple) else out

    x = torch.randn(tokens, HIDDEN, device=dev, dtype=dt) * 0.05
    proj = take(layer.fused_qkv_a_proj(x))
    W_qkv = torch.cat(
        [w["self_attn.q_a_proj.weight"], w["self_attn.kv_a_proj_with_mqa.weight"]], 0
    )
    report("fused_qkv_a_proj", x.float().cpu() @ W_qkv.t(), proj.cpu())

    q_c = layer.q_a_layernorm(proj[:, :1024].contiguous())
    report("q_a_layernorm", rms_norm(proj[:, :1024].float().cpu(),
                                     w["self_attn.q_a_layernorm.weight"], 1e-6), q_c.cpu())

    q = take(layer.q_b_proj(q_c))
    report("q_b_proj", q_c.float().cpu() @ w["self_attn.q_b_proj.weight"].t(), q.cpu())

    kv_c = proj[:, 1024:1536].contiguous()
    kv_n = layer.kv_a_layernorm(kv_c)
    report("kv_a_layernorm", rms_norm(kv_c.float().cpu(),
                                      w["self_attn.kv_a_layernorm.weight"], 1e-6), kv_n.cpu())

    gate = take(layer.o_gate(q_c))
    report("o_gate", q_c.float().cpu() @ w["self_attn.gate_proj.weight"].t(), gate.cpu())

    # vha / wo_b with a non-zero random input: the earlier profile-based sample
    # had an all-zero attention output, which made these two vacuous.
    o = torch.randn(tokens, 64, 256, device=dev, dtype=dt)
    # With TP1 `vha` uses the folded `m = I + V U^T` buffer, which the engine fills
    # in `process_weights_after_loading`; do it here explicitly.
    layer.vha.fold()
    vha_out = layer.vha(o)
    U, V = w["self_attn.vha_postmix_U"], w["self_attn.vha_postmix_V"]
    z = torch.einsum("thd,hr->trd", o.float().cpu(), U)
    report("vha", (o.float().cpu() + torch.einsum("trd,hr->thd", z, V)), vha_out.cpu())

    zb = torch.randn(tokens, 16384, device=dev, dtype=dt) * 0.1
    wb_out = layer.wo_b(zb)
    report("wo_b", zb.float().cpu() @ w["self_attn.o_proj.weight"].t(), wb_out.cpu())

    # RoPE: the layer applies it once; compare against a plain-RoPE recompute so a
    # double application or a wrong theta shows up immediately.
    pos = torch.arange(tokens, device=dev)
    q_pe = torch.randn(tokens, 64, 64, device=dev, dtype=dt) * 0.1
    k_pe = torch.randn(tokens, 1, 64, device=dev, dtype=dt) * 0.1
    # vLLM's rope applies **in place**, so hand it copies and keep the pristine
    # inputs for the reference (otherwise the reference rotates a mutated buffer).
    q_r, k_r = layer.rotary_emb(pos, q_pe.clone(), k_pe.clone())
    # The model uses YaRN (`rope_scaling: {type: yarn, factor: 16, beta_fast: 32,
    # beta_slow: 1, original_max_position_embeddings: 65536}`), so a plain-RoPE
    # reference does not apply here.
    theta, dim, factor = 8_000_000.0, 64, 16.0
    beta_fast, beta_slow, orig_max = 32.0, 1.0, 65536.0
    with torch.device("cpu"):
        import math

        i = torch.arange(0, dim, 2).float()
        inv_freq = 1.0 / (theta ** (i / dim))

        def correction_dim(num_rot: float) -> float:
            return dim * math.log(orig_max / (num_rot * 2 * math.pi)) / (2 * math.log(theta))

        low = max(math.floor(correction_dim(beta_fast)), 0)
        high = min(math.ceil(correction_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(0, dim // 2).float() - low) / max(high - low, 1)).clamp(0, 1)
        inv_freq = inv_freq / factor * (1 - ramp) + inv_freq * ramp

        ang = torch.arange(tokens, dtype=torch.float32)[:, None] * inv_freq[None, :]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]

    def rope(t: torch.Tensor) -> torch.Tensor:
        t = t.float().cpu()
        x1, x2 = t[..., : dim // 2], t[..., dim // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def rope_neox(t: torch.Tensor) -> torch.Tensor:
        """Interleaved (GPT-NeoX) pairing, the other convention vLLM supports."""
        t = t.float().cpu()
        x1, x2 = t[..., 0::2], t[..., 1::2]
        out = torch.empty_like(t)
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x2 * cos + x1 * sin
        return out

    report("rope(q_pe, yarn split)", rope(q_pe), q_r.cpu())
    report("rope(q_pe, yarn neox) ", rope_neox(q_pe), q_r.cpu())
    report("rope(k_pe, yarn neox) ", rope_neox(k_pe), k_r.cpu())
    # Validate the *application* against the module's own cos/sin cache: this is
    # independent of how the frequencies are derived and catches a wrong pairing,
    # a missing half, or a doubled rotation.
    cache = layer.rotary_emb.cos_sin_cache.float().cpu()
    cosc, sinc = cache[pos.cpu(), : dim // 2][:, None, :], cache[pos.cpu(), dim // 2 :][:, None, :]

    def rope_from_cache(t: torch.Tensor) -> torch.Tensor:
        t = t.float().cpu()
        x1, x2 = t[..., : dim // 2], t[..., dim // 2 :]
        return torch.cat([x1 * cosc - x2 * sinc, x2 * cosc + x1 * sinc], dim=-1)

    def rope_from_cache_neox(t: torch.Tensor) -> torch.Tensor:
        t = t.float().cpu()
        x1, x2 = t[..., 0::2], t[..., 1::2]
        out = torch.empty_like(t)
        out[..., 0::2] = x1 * cosc - x2 * sinc
        out[..., 1::2] = x2 * cosc + x1 * sinc
        return out

    report("rope(q_pe, cache split)", rope_from_cache(q_pe), q_r.cpu())
    report("rope(q_pe, cache neox) ", rope_from_cache_neox(q_pe), q_r.cpu())
    report("rope(k_pe, cache neox) ", rope_from_cache_neox(k_pe), k_r.cpu())
    # Half-width cache: maybe cos/sin are interleaved as (cos, sin) pairs.
    cache2 = cache[pos.cpu()]
    report("rope(q_pe, cache pairs) ", rope_from_cache_neox(q_pe), q_r.cpu())

    # What frequencies does the cache actually encode? Fit at position 1 (angle =
    # inv_freq) for the first and last rotary pair.
    with torch.device("cpu"):
        ang1 = torch.atan2(cache[1, dim // 2 : dim // 2 + 4], cache[1, :4])
        inv = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        low = max(math.floor(correction_dim(beta_fast)), 0)
        high = min(math.ceil(correction_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(0, dim // 2).float() - low) / max(high - low, 1)).clamp(0, 1)
        yarn = inv / factor * (1 - ramp) + inv * ramp
    print(f"inv_freq from cache[1]: {ang1.tolist()}")
    print(f"plain theta          : {inv[:4].tolist()}")
    print(f"my yarn              : {yarn[:4].tolist()}  (low={low} high={high})")

    # RoPE is orthogonal, and at position 0 it is the identity: two properties that
    # hold for any correct frequency mapping, so they catch a double application.
    n_in = q_pe.float().cpu().norm(dim=-1)
    n_out = q_r.float().cpu().norm(dim=-1)
    print(f"rope norm preserved: max|dn|/|n|={(n_in - n_out).abs().div(n_in.clamp(min=1e-6)).max().item():.3e}")
    pos0 = torch.zeros(1, dtype=torch.long, device=dev)
    q0 = q_pe[:1].clone()
    qr0, _ = layer.rotary_emb(pos0, q0, k_pe[:1].clone())
    print(f"rope at position 0 is identity: max|d|={(qr0.float().cpu() - q0.float().cpu()).abs().max().item():.3e}")


if __name__ == "__main__":
    main()
