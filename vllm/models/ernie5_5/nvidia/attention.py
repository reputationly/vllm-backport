# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HCA and DSA attention for ERNIE 5 (NVIDIA)."""

import copy
import dataclasses
import math
import os
import pathlib
from typing import cast

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, CUDAGraphMode, VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import downcast_to_mxfp
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.deepseek_v4.ampere.ampere_sparse import DeepseekV4AmpereMLAAttention
from vllm.models.deepseek_v4.attention import DeepseekV4Attention
from vllm.models.deepseek_v4.common.ops.fused_indexer_q import MXFP4_BLOCK_SIZE
from vllm.models.deepseek_v4.compressor import DeepseekCompressor
from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
    DeepseekV4FlashInferMLAAttention,
)
from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata, has_deep_gemm
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.triton_mla_sparse import (
    TritonMLASparseBackend,
    TritonMLASparseImpl,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerBackend,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerMetadataBuilder,
    dsa_indexer_uses_fp4,
    get_max_prefill_buffer_size,
)
import vllm.v1.attention.ops.rocm_aiter_mla_sparse as shardq_ops
from vllm.v1.attention.ops.flashmla import (
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
)
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.workspace import current_workspace_manager

from vllm.models.ernie5_5.config import Ernie5_5Config

from .quant_config import keeps_fp8_wo_a

logger = init_logger(__name__)

VHA_RANK = 16
# FlashMLA sparse and the paged MQA logits kernels both use 64-token pages.
DSA_BLOCK_SIZE = 64
INDEXER_QUANT_BLOCK = 128

_DSA_LAYERS: list[object] = []
_HCA_LAYERS: list[object] = []
_FAULT_POST_HOOKS: list[object] = []
_DSA_KV_HEAD_SIZE = 576
_VHA_BF16_LOGGED = False


def _ernie_log(msg: str) -> None:
    print(f"[ernie-compat] {msg}", flush=True)


def _install_stage_dump(module, name: str, outdir) -> None:
    """Dump one call per stage for small, non-captured inputs."""

    def hook(mod, args, kwargs, output):
        if torch.cuda.is_current_stream_capturing():
            return output
        try:
            probe = args[0] if args else None
            if not torch.is_tensor(probe):
                return output
            tokens = int(probe.shape[0])
            if tokens > 256:
                return output
            path = outdir / f"stage_{name}_last.pt"
            ins = [
                a.detach().float().cpu() if torch.is_tensor(a) else a for a in args
            ]
            if isinstance(output, tuple):
                out = tuple(
                    o.detach().float().cpu() if torch.is_tensor(o) else o
                    for o in output
                )
            else:
                out = output.detach().float().cpu() if torch.is_tensor(output) else output
            torch.save({"in": ins, "out": out}, path)
            _ernie_log(f"stage dumped: {name} T={tokens}")
        except Exception as exc:
            _ernie_log(f"stage {name} dump skipped: {type(exc).__name__}: {exc}")
        return output

    module.register_forward_hook(hook, with_kwargs=True)


def _install_indexer_dump(layer, outdir) -> None:
    """Record the indexer's internal tensors for offline comparison."""
    indexer = getattr(layer, "indexer", None)
    if indexer is None:
        return
    record: dict[str, torch.Tensor] = {}
    path = outdir / "indexer_stages.pt"
    min_tokens = int(os.getenv("ERNIE_DUMP_MIN_TOKENS", "8"))

    def save(name, value) -> None:
        if not torch.is_tensor(value):
            return
        if value.shape[0] < min_tokens:
            return
        record[name] = value.detach().float().cpu()
        torch.save(record, path)

    def wrap_module(module, name) -> None:
        if module is None:
            return
        orig = module.forward

        def forward(*a, **kw):
            out = orig(*a, **kw)
            tensor = out[0] if isinstance(out, tuple) else out
            save(name, tensor)
            return out

        module.forward = forward

    wrap_module(getattr(indexer, "wq_b", None), "wq_b_out")
    wrap_module(getattr(indexer, "wk_weights_proj", None), "wk_weights_out")
    wrap_module(getattr(indexer, "k_norm", None), "k_norm_out")

    rope = getattr(indexer, "rotary_emb", None)
    if rope is not None:
        orig_rope = rope.forward

        def rope_forward(positions, q_pe, k_pe):
            save("rope_q_in", q_pe)
            save("rope_k_in", k_pe)
            q_out, k_out = orig_rope(positions, q_pe, k_pe)
            save("rope_q_out", q_out)
            save("rope_k_out", k_out)
            save("rope_positions", positions)
            return q_out, k_out

        rope.forward = rope_forward

    global hadamard_rows, per_token_group_quant_fp8
    orig_had = hadamard_rows

    def hadamard_rec(x):
        out = orig_had(x)
        save("hadamard_in_3d" if x.dim() == 3 else "hadamard_in_2d", x)
        save("hadamard_out_3d" if x.dim() == 3 else "hadamard_out_2d", out)
        return out

    hadamard_rows = hadamard_rec

    orig_quant = per_token_group_quant_fp8

    def quant_rec(x, *a, **kw):
        out = orig_quant(x, *a, **kw)
        vals, scales = out[0], out[1]
        save("fp8_vals", vals)
        save("fp8_scales", scales)
        return out

    per_token_group_quant_fp8 = quant_rec
    _ernie_log("indexer internals recorder installed")


def _install_dump_hook(layer) -> None:
    """Dump a DSA layer's inputs/outputs and sparse-kernel tensors."""
    import pathlib

    if getattr(layer, "_ernie_dumped", False):
        return
    layer._ernie_dumped = True
    outdir = pathlib.Path(os.getenv("ERNIE_DUMP_DIR", "/tmp/dump7"))
    outdir.mkdir(parents=True, exist_ok=True)
    overwrite = os.getenv("ERNIE_DUMP_OVERWRITE") == "1"

    def hook(module, args, kwargs, output):
        if not overwrite and (outdir / "done").exists():
            return output
        hidden_states = kwargs.get("hidden_states", args[1] if len(args) > 1 else None)
        positions = kwargs.get("positions", args[0] if args else None)
        if hidden_states is None or positions is None:
            return output
        min_tokens = int(os.getenv("ERNIE_DUMP_MIN_TOKENS", "8"))
        if not torch.is_tensor(hidden_states) or hidden_states.shape[0] < min_tokens:
            return output
        if not torch.is_tensor(positions) or int(positions.max()) < min_tokens:
            return output
        torch.save(
            {
                "hidden_states": hidden_states.detach().float().cpu(),
                "positions": positions.detach().cpu(),
                "out": output.detach().float().cpu(),
                "attn_sink": module.attn_sink.detach().float().cpu(),
                "indexer_raw": (
                    module.indexer.indexer_op.topk_indices_buffer[
                        : hidden_states.shape[0]
                    ].detach().cpu()
                    if getattr(module, "indexer", None) is not None
                    and getattr(module.indexer, "indexer_op", None) is not None
                    else None
                ),
                "topk": (
                    module.indexer.topk_indices_buffer[
                        : hidden_states.shape[0]
                    ].detach().cpu()
                    if getattr(module, "indexer", None) is not None
                    and getattr(module.indexer, "topk_indices_buffer", None) is not None
                    else None
                ),
            },
            outdir / "layer7.pt",
        )
        if not overwrite:
            (outdir / "done").write_text("1")
        _ernie_log(f"dumped layer7 to {outdir}")
        return output

    layer.register_forward_hook(hook, with_kwargs=True)

    impl = layer.mla_attn.impl
    orig_kernel = impl._forward_bf16_kv

    def recording_kernel(q, kv_rows, topk_indices_global, attn_metadata):
        out = orig_kernel(q, kv_rows, topk_indices_global, attn_metadata)
        kernel_path = outdir / "kernel.pt"
        if torch.cuda.is_current_stream_capturing():
            return out
        if (kernel_path.exists() and not overwrite) or q.shape[0] < 16:
            return out
        try:
            unique_idx = torch.unique(topk_indices_global[topk_indices_global >= 0])
            payload = {
                "q": q.detach().float().cpu(),
                "kv_unique": kv_rows[unique_idx].detach().cpu(),
                "kv_unique_idx": unique_idx.detach().cpu(),
                "kv_num_rows": int(kv_rows.shape[0]),
                "topk_max": int(topk_indices_global.max()),
                "topk_min": int(topk_indices_global[topk_indices_global >= 0].min()),
                "topk": topk_indices_global.detach().cpu(),
                "sinks": (
                    None
                    if getattr(impl, "sinks", None) is None
                    else impl.sinks.detach().float().cpu()
                ),
                "out": out.detach().float().cpu(),
                "scale": float(impl.softmax_scale),
            }
            torch.save(payload, kernel_path)
            _ernie_log(f"dumped sparse-MLA kernel tensors to {kernel_path}")
        except Exception as exc:
            _ernie_log(f"kernel dump skipped: {type(exc).__name__}: {exc}")
        return out

    impl._forward_bf16_kv = recording_kernel

    if os.getenv("ERNIE_DUMP_INDEXER") == "1":
        _install_indexer_dump(layer, outdir)

    stages = (
        "fused_qkv_a_proj",
        "q_a_layernorm",
        "q_b_proj",
        "kv_a_layernorm",
        "rotary_emb",
        "o_gate",
        "vha",
        "wo_b",
    )
    for name in stages:
        module = getattr(layer, name, None)
        if module is not None:
            _install_stage_dump(module, name, outdir)
    _ernie_log("dump hook installed on DSA layer (module + kernel + stages)")


def verify_ernie_sinks() -> None:
    for layer in _DSA_LAYERS:
        impl = getattr(getattr(layer, "mla_attn", None), "impl", None)
        sinks = getattr(impl, "sinks", None)
        if sinks is None or sinks is not layer.attn_sink:
            raise RuntimeError("ERNIE DSA sink is not the layer's attn_sink tensor")
        if sinks.dtype != torch.float32:
            raise RuntimeError(f"ERNIE DSA sink dtype {sinks.dtype} is not fp32")
        if os.getenv("ERNIE_FAULT") != "sink_off" and not torch.isfinite(sinks).all():
            raise RuntimeError("ERNIE DSA sink has NaN/inf after loading")
        _ernie_log(
            f"dsa sink ok: numel={sinks.numel()} fp32 finite "
            f"ptr={sinks.data_ptr()} == attn_sink {layer.attn_sink.data_ptr()}"
        )


def hadamard_rows(x: torch.Tensor) -> torch.Tensor:
    """Hadamard transform per row, zero-padded around a hadacore tail overrun."""
    num_rows = x.shape[0]
    pad = -num_rows % max(1, 512 // x.shape[1])
    if pad:
        x = nn.functional.pad(x, (0, 0, 0, pad))
    return ops.hadacore_transform(x, inplace=False)[:num_rows]


def _check_attn_tp(config: Ernie5_5Config) -> None:
    tp_size = get_tensor_model_parallel_world_size()
    for name in ("o_groups", "num_attention_heads", "hybrid_mla_num_attention_heads"):
        if getattr(config, name) % tp_size:
            raise ValueError(
                f"ERNIE 5.5 attention TP size {tp_size} must divide "
                f"{name}={getattr(config, name)}."
            )


class VHAPostMix(nn.Module):
    """Head mixing ``o[h] <- sum_g m[h, g] * o[g]`` with ``m = I + V @ U^T``."""

    def __init__(self, num_heads: int, rank: int = VHA_RANK) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        num_local_heads = num_heads // self.tp_size
        self.U = nn.Parameter(torch.zeros(num_local_heads, rank), requires_grad=False)
        self.V = nn.Parameter(torch.zeros(num_local_heads, rank), requires_grad=False)
        for param in (self.U, self.V):
            set_weight_attrs(param, {"weight_loader": self._load_local_heads})
        if self.tp_size == 1:
            self.register_buffer("m", torch.eye(num_heads), persistent=False)

    def _load_local_heads(self, param: nn.Parameter, loaded: torch.Tensor) -> None:
        rows = param.shape[0]
        param.data.copy_(loaded[self.tp_rank * rows : (self.tp_rank + 1) * rows])

    def fold(self) -> None:
        if self.tp_size != 1:
            return
        # Recomputed from U/V each time so repeated calls and weight
        # reloads stay idempotent; in place to keep CUDA graph addresses.
        eye = torch.eye(self.U.shape[0], dtype=self.U.dtype, device=self.U.device)
        self.m.copy_(torch.addmm(eye, self.V, self.U.t()))

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        # o: [num_tokens, num_local_heads, head_dim]
        if self.tp_size == 1:
            return torch.matmul(self.m, o)
        # TP: o + V @ all_reduce(U^T @ o) over this rank's heads, in fp32.
        num_tokens = o.shape[0]
        u = self.U.t().expand(num_tokens, -1, -1)
        z = torch.bmm(u, o, out_dtype=torch.float32)
        if os.getenv("ERNIE_VHA_AR_DTYPE") == "bf16":
            global _VHA_BF16_LOGGED
            if not _VHA_BF16_LOGGED:
                _VHA_BF16_LOGGED = True
                _ernie_log("vha all-reduce payload -> bf16 (fp32 compute preserved)")
            z = tensor_model_parallel_all_reduce(z.to(torch.bfloat16)).float()
        else:
            z = tensor_model_parallel_all_reduce(z)
        v = self.V.float().expand(num_tokens, -1, -1)
        return torch.bmm(v, z).add_(o).to(o.dtype)


def fold_vha(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, VHAPostMix):
            module.fold()


class Ernie5_5Compressor(DeepseekCompressor):
    """Keeps C128 compression in piecewise CUDA graphs (upstream #59709)."""

    def forward(self, *args, **kwargs):
        metadata = get_forward_context().attn_metadata
        if torch.cuda.is_current_stream_capturing() and isinstance(metadata, dict):
            name = self.state_cache.prefix
            state = metadata.get(name)
            if state is not None and state.c128_boundary is False:
                metadata[name] = dataclasses.replace(state, c128_boundary=None)
        return super().forward(*args, **kwargs)


class Ernie5_5HCAAttentionMixin:
    """Adds the ERNIE 5 gate and VHA to an HCA attention class."""

    def __init__(self, vllm_config: VllmConfig, prefix: str, **kwargs) -> None:
        _check_attn_tp(vllm_config.model_config.hf_config)
        super().__init__(vllm_config, prefix, **kwargs)  # type: ignore[call-arg]
        # wo_a stays FP8 only for 128x128 block-FP8 checkpoints.
        if not keeps_fp8_wo_a(vllm_config.quant_config):
            self.wo_a = ColumnParallelLinear(
                self.wo_a.input_size,
                self.wo_a.output_size,
                bias=False,
                quant_config=None,
                return_bias=False,
                prefix=f"{prefix}.wo_a",
            )
            self.wo_a.is_bmm = True
            self.wo_a.bmm_batch_size = self.n_local_groups
        # Split by group like wo_a.
        self.o_gate = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_groups * self.o_lora_rank,
            bias=False,
            quant_config=vllm_config.quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_gate",
        )
        self.vha = VHAPostMix(self.n_heads)
        if getattr(self, "compressor", None) is not None:
            self.compressor.__class__ = Ernie5_5Compressor

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        o_padded = torch.empty(
            (num_tokens, self.padded_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        qr_kv, kv_score, indexer_kv_score, indexer_weights = (
            self._run_parallel_input_projections(hidden_states)
        )
        qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
        gate = self.o_gate(qr)
        self._prepare_and_attn_fn(
            hidden_states,
            qr,
            kv,
            qr_scale,
            kv_score,
            indexer_kv_score,
            indexer_weights,
            positions,
            o_padded,
        )
        # VHA acts on the head axis and inverse RoPE on the dim axis, so
        # mixing before the fused inverse-RoPE o_proj is exact.
        o = self.vha(o_padded[:, : self.n_local_heads, :])
        return deep_gemm_fp8_o_proj(
            o,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.wo_a,
            lambda z: self.wo_b(z * torch.sigmoid(gate)),
            n_groups=self.n_local_groups,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
            o_lora_rank=self.o_lora_rank,
            einsum_recipe=self._einsum_recipe,
            tma_aligned_scales=self._tma_aligned_scales,
        )


class Ernie5_5HCAFlashInferAttention(
    Ernie5_5HCAAttentionMixin, DeepseekV4FlashInferMLAAttention
):
    """HCA layer on FlashInfer TRTLLM-gen sparse MLA (bf16 KV cache)."""


class Ernie5_5HCAFlashMLAAttention(
    Ernie5_5HCAAttentionMixin, DeepseekV4FlashMLAAttention
):
    """HCA layer on FlashMLA sparse MLA (``fp8_ds_mla`` KV cache)."""


class Ernie5_5HCA_Ampere(Ernie5_5HCAAttentionMixin, DeepseekV4AmpereMLAAttention):
    """HCA layer on the SM8x DSV4 attention (bf16 o_proj + VHA + gate)."""

    forward = DeepseekV4AmpereMLAAttention.forward

    def __init__(self, vllm_config: VllmConfig, prefix: str, **kwargs) -> None:
        self._ernie_gate = None
        super().__init__(vllm_config, prefix, **kwargs)
        self.wo_b.register_forward_pre_hook(self._ernie_apply_o_gate)
        _HCA_LAYERS.append(self)
        _apply_ernie_fault(self, is_hca=True)

    def _split_qkv_and_norm(self, qr_kv):
        qr, qr_scale, kv = super()._split_qkv_and_norm(qr_kv)
        if qr_scale is not None:
            raise RuntimeError("ERNIE o_gate needs the bf16 q-lora activations")
        self._ernie_gate = self.o_gate(qr)
        return qr, qr_scale, kv

    def _o_proj(self, o, positions):
        if not isinstance(o, torch.Tensor) or self._wo_b_scale is not None:
            raise RuntimeError("ERNIE o_proj needs the bf16 einsum + wo_b path")
        return super()._o_proj(self.vha(o), positions)

    def _ernie_apply_o_gate(self, module, args):
        if self._ernie_gate is None:
            return None
        (z,) = args
        return (z * torch.sigmoid(self._ernie_gate).view_as(z),)


def select_ernie5_5_hca_cls(kv_cache_dtype: str) -> type[DeepseekV4Attention]:
    """ERNIE HCA uses the SM8x DSV4 attention path on NVIDIA."""
    return Ernie5_5HCA_Ampere


def packed_block_stride_alignment(vllm_config: VllmConfig) -> int:
    """Byte alignment of the block stride that every layer's page shares.

    The paged MQA logits kernel needs 512B, and the FlashInfer HCA and
    FlashMLA sparse kernels view their bf16 KV caches as flat rows, so the
    stride must also be a whole number of HCA and DSA rows.
    """
    hf_config = vllm_config.model_config.hf_config
    hca_row = hf_config.head_dim * 2
    dsa_row = (hf_config.mla_kv_lora_rank + hf_config.mla_qk_rope_head_dim) * 2
    return math.lcm(512, hca_row, dsa_row)


def _dsa_page_spec(spec: KVCacheSpec, vllm_config: VllmConfig) -> KVCacheSpec:
    return dataclasses.replace(
        spec,
        block_size=DSA_BLOCK_SIZE,
        block_stride_alignment=packed_block_stride_alignment(vllm_config),
    )


@triton.jit
def _merge_swa_topk_kernel(
    topk_ptr,
    out_ptr,
    positions_ptr,
    topk_stride,
    out_stride,
    WINDOW: tl.constexpr,
    TOPK: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    seq_len = tl.load(positions_ptr + row).to(tl.int32) + 1
    indexer_len = tl.minimum(tl.maximum(seq_len - WINDOW, 0), TOPK)
    swa_len = tl.minimum(seq_len, WINDOW)
    cols = tl.arange(0, BLOCK)
    is_topk = cols < indexer_len
    topk = tl.load(topk_ptr + row * topk_stride + cols, mask=is_topk, other=-1)
    swa_idx = seq_len - swa_len + cols - indexer_len
    vals = tl.where(is_topk, topk, tl.where(cols < indexer_len + swa_len, swa_idx, -1))
    tl.store(out_ptr + row * out_stride + cols, vals, mask=cols < WIDTH)


def merge_swa_topk(
    topk_indices: torch.Tensor,
    out: torch.Tensor,
    positions: torch.Tensor,
    window: int,
) -> None:
    """Write each indexer top-k row followed by the sliding window into `out`.

    Each row becomes ``[topk[:n] | seq-w .. seq-1 | -1 ...]`` with request-local
    token indices, where ``n = min(max(seq - window, 0), topk)``, ``w =
    min(seq, window)`` and ``seq = position + 1``. The indexer writes its
    output assuming a row stride of ``topk``, so it cannot fill `out` directly.

    Args:
        topk_indices: ``[num_tokens, topk]`` int32 indexer output.
        out: ``[num_tokens, width]`` int32 buffer, ``width >= topk + window``.
        positions: ``[num_tokens]`` token positions.
        window: Sliding window size.

    """
    num_tokens = positions.shape[0]
    if num_tokens == 0:
        return
    topk, width = topk_indices.shape[1], out.shape[1]
    assert width >= topk + window
    _merge_swa_topk_kernel[(num_tokens,)](
        topk_indices,
        out,
        positions,
        topk_indices.stride(0),
        out.stride(0),
        WINDOW=window,
        TOPK=topk,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
    )


class Ernie5_5IndexerMetadataBuilder(DeepseekV32IndexerMetadataBuilder):
    """Excludes the trailing sliding window from the indexer KV range."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.window = self.vllm_config.model_config.hf_config.sliding_window
        self.windowed_seq_lens_buffer = torch.zeros_like(self.decode_seq_lens_buffer)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekV32IndexerMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if metadata.prefill is not None:
            metadata.prefill.chunks = [
                dataclasses.replace(
                    chunk,
                    cu_seqlen_ke=torch.maximum(
                        chunk.cu_seqlen_ke - self.window, chunk.cu_seqlen_ks
                    ),
                )
                for chunk in metadata.prefill.chunks
            ]
        if metadata.decode is not None:
            seq_lens = metadata.decode.seq_lens
            windowed = self.windowed_seq_lens_buffer[: seq_lens.numel()].view(
                seq_lens.shape
            )
            torch.sub(seq_lens, self.window, out=windowed)
            windowed.clamp_min_(0)
            schedule_metadata = metadata.decode.schedule_metadata
            if current_platform.is_cuda() and has_deep_gemm():
                schedule = get_paged_mqa_logits_metadata(
                    windowed,
                    self.kv_cache_spec.num_states,
                    self.num_sms,
                    indices=metadata.decode.indices,
                )
                schedule_metadata = self.scheduler_metadata_buffer[: schedule.shape[0]]
                schedule_metadata[:] = schedule
            metadata.decode = dataclasses.replace(
                metadata.decode,
                seq_lens=windowed,
                schedule_metadata=schedule_metadata,
            )
        return metadata


def _dsa_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
    # DSA layers own a 64-token KV group, so their kernel block stays 64. A
    # multiple (instead of exactly 64) lets KV connectors, which pick one kernel
    # block size for all backends, keep the 256-token manager block.
    return [MultipleOf(DSA_BLOCK_SIZE)]


class Ernie5_5FlashMLASparseImpl(TritonMLASparseImpl):
    def __init__(self, *args, sinks: torch.Tensor | None = None, **kwargs) -> None:
        if sinks is None:
            raise RuntimeError("ERNIE DSA requires attention sinks")
        super().__init__(*args, sinks=sinks, **kwargs)
        _ernie_log(
            f"impl id={id(self)} created sinks_id={id(sinks)} "
            f"sinks={sinks.numel()} dtype={sinks.dtype} "
            f"in_dict={'sinks' in self.__dict__} "
            f"in_params={'sinks' in getattr(self, '_parameters', {})}"
        )


class Ernie5_5FlashMLASparseBackend(TritonMLASparseBackend):
    @staticmethod
    def get_name() -> str:
        return "ERNIE_TRITON_MLA_SPARSE"

    @staticmethod
    def get_impl_cls() -> type[Ernie5_5FlashMLASparseImpl]:
        return Ernie5_5FlashMLASparseImpl

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    get_supported_kernel_block_sizes = staticmethod(_dsa_kernel_block_sizes)


class Ernie5_5IndexerBackend(DeepseekV32IndexerBackend):
    # Keeps the parent name: shared MLA code keys on it.

    get_supported_kernel_block_sizes = staticmethod(_dsa_kernel_block_sizes)

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # The 64-token DSA pages are packed beside the 256-token HCA pages
        # inside each block, so the block dim must be outermost.
        return (KVCacheLayout.BLNHC, KVCacheLayout.BLHNC)

    @staticmethod
    def get_builder_cls() -> type[Ernie5_5IndexerMetadataBuilder]:
        return Ernie5_5IndexerMetadataBuilder


class Ernie5_5IndexerCache(DeepseekV32IndexerCache):
    def get_kv_cache_config(self, vllm_config: VllmConfig):
        cfg = super().get_kv_cache_config(vllm_config)
        spec = _dsa_page_spec(cfg.spec, vllm_config)
        _ernie_log(
            f"kv spec {type(self).__name__}: block={spec.block_size} "
            f"page={spec.page_size_bytes} align={spec.block_stride_alignment} "
            f"dtype={spec.dtype}"
        )
        return dataclasses.replace(cfg, spec=spec)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Ernie5_5IndexerBackend


@triton.jit
def _store_indexer_fp4(
    values_ptr,
    scales_ptr,
    cache_ptr,
    slots_ptr,
    values_stride,
    scales_stride,
    cache_stride,
    PAGE_SIZE: tl.constexpr,
    VALUE_BYTES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot < 0:
        return
    page_base = slot // PAGE_SIZE * cache_stride
    offset = slot % PAGE_SIZE
    values = tl.arange(0, VALUE_BYTES)
    scales = tl.arange(0, SCALE_BYTES)
    # DeepGEMM pages hold all packed values first, then all UE8M0 scales.
    tl.store(
        cache_ptr + page_base + offset * VALUE_BYTES + values,
        tl.load(values_ptr + row * values_stride + values),
    )
    tl.store(
        cache_ptr + page_base + PAGE_SIZE * VALUE_BYTES + offset * SCALE_BYTES + scales,
        tl.load(scales_ptr + row * scales_stride + scales),
    )


class Ernie5_5Indexer(nn.Module):
    """Lightning indexer scoring the tokens older than the sliding window."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Ernie5_5Config,
        quant_config: QuantizationConfig | None,
        cache_config: CacheConfig,
        topk_indices_buffer: torch.Tensor | None,
        swa_topk_buffer: torch.Tensor | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.n_head = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.mla_qk_rope_head_dim
        self.use_fp4_kv = dsa_indexer_uses_fp4(vllm_config)
        if self.use_fp4_kv:
            parallel_config = vllm_config.parallel_config
            pcp_size = parallel_config.prefill_context_parallel_size
            dcp_size = parallel_config.decode_context_parallel_size
            # The external FP4 cache writer does not handle CP-sharded inputs.
            if pcp_size != 1 or dcp_size != 1:
                raise NotImplementedError(
                    "ERNIE 5.5 MXFP4 indexer currently requires PCP=DCP=1 "
                    "(prefill_context_parallel_size=1 and "
                    "decode_context_parallel_size=1). "
                    f"Got PCP={pcp_size}, DCP={dcp_size}."
                )
        logger.info_once(
            "Using %s indexer cache for Lightning Indexer.",
            "MXFP4" if self.use_fp4_kv else "FP8",
        )
        self.wq_b = ReplicatedLinear(
            config.mla_q_lora_rank,
            self.n_head * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [self.head_dim, self.n_head],
            bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.wk_weights_proj",
        )
        self.k_norm = LayerNorm(self.head_dim, eps=1e-6)
        self.rotary_emb = get_rope(
            self.rope_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=True,
            rope_parameters=config.mla_rope_parameters,
        )
        # The hadacore transform is orthonormal, so only the usual softmax and
        # head-count scaling is folded into the weights.
        self.weights_scale = self.head_dim**-0.5 * self.n_head**-0.5
        # Read by the sparse MLA impl through its indexer, so this holds the
        # merged rows; the op writes its top-k to a buffer of row stride topk.
        self.topk_indices_buffer = swa_topk_buffer
        if self.use_fp4_kv:
            # MXFP4 stores two values per byte plus one UE8M0 byte per 32 values.
            # head_dim bytes = 64 packed values + 4 UE8M0 scales = 68.
            k_cache_head_dim = self.head_dim // 2 + self.head_dim // MXFP4_BLOCK_SIZE
        else:
            # head_dim bytes = 128 fp8 + 4 fp32 scale = 132.
            k_cache_head_dim = self.head_dim + self.head_dim // INDEXER_QUANT_BLOCK * 4
        self.k_cache = Ernie5_5IndexerCache(
            head_dim=k_cache_head_dim,
            dtype=torch.uint8,
            prefix=f"{prefix}.k_cache",
            cache_config=cache_config,
        )
        self.indexer_op = SparseAttnIndexer(
            self.k_cache,
            INDEXER_QUANT_BLOCK,
            "ue8m0",
            config.index_topk,
            self.head_dim,
            vllm_config.model_config.max_model_len,
            get_max_prefill_buffer_size(vllm_config),
            topk_indices_buffer,
            skip_k_cache_insert=self.use_fp4_kv,
            use_fp4_cache=self.use_fp4_kv,
        )

    def forward(
        self, hidden_states: torch.Tensor, qr: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        q, _ = self.wq_b(qr)
        q = q.view(-1, self.n_head, self.head_dim)
        kw, _ = self.wk_weights_proj(hidden_states)
        k, weights = kw.split([self.head_dim, self.n_head], dim=-1)
        k = self.k_norm(k)

        nope_dim = self.head_dim - self.rope_dim
        q_pe, q_nope = q.split([self.rope_dim, nope_dim], dim=-1)
        k_pe, k_nope = k.split([self.rope_dim, nope_dim], dim=-1)
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe.unsqueeze(1))
        q = torch.cat([q_pe.reshape(-1, self.n_head, self.rope_dim), q_nope], -1)
        k = torch.cat([k_pe.reshape(-1, self.rope_dim), k_nope], dim=-1)
        q = hadamard_rows(q.view(-1, self.head_dim))
        k = hadamard_rows(k)

        if self.use_fp4_kv:
            q, q_scale = self._quantize_fp4(q, k)
            # Group-32 Q scales travel with Q and cannot be folded into weights.
            # The FP4 logits kernels take FP32 weights.
            weights = weights.float() * self.weights_scale
            q_with_scale = (q, q_scale)
        else:
            q, q_scale = per_token_group_quant_fp8(
                q, INDEXER_QUANT_BLOCK, column_major_scales=False, use_ue8m0=True
            )
            q = q.view(-1, self.n_head, self.head_dim)
            weights = weights * q_scale.view(-1, self.n_head) * self.weights_scale
            q_with_scale = (q, None)
        return self.indexer_op(
            hidden_states, q_with_scale, None if self.use_fp4_kv else k, weights
        )

    def _quantize_fp4(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Small row tiles keep decode Q from underfilling the GPU.
        q_values, q_scales, _ = downcast_to_mxfp(
            q,
            axis=-1,
            BLOCK_OUT_DIM=4 if q.shape[0] <= 1024 else 16,
            BLOCK_QUANT_DIM=self.head_dim,
        )
        metadata = get_forward_context().attn_metadata
        # Profiling has neither an allocated cache nor a real slot mapping.
        if isinstance(metadata, dict):
            cache = self.k_cache.kv_cache
            slots = metadata[self.k_cache.prefix].slot_mapping
            num_tokens = min(k.shape[0], slots.numel())
            if num_tokens:
                k_values, k_scales, _ = downcast_to_mxfp(
                    k[:num_tokens],
                    axis=-1,
                    BLOCK_OUT_DIM=min(triton.next_power_of_2(num_tokens), 32),
                    BLOCK_QUANT_DIM=self.head_dim,
                )
                _store_indexer_fp4[(num_tokens,)](
                    k_values,
                    k_scales,
                    cache,
                    slots,
                    k_values.stride(0),
                    k_scales.stride(0),
                    cache.stride(0),
                    PAGE_SIZE=cache.shape[1],
                    VALUE_BYTES=self.head_dim // 2,
                    SCALE_BYTES=self.head_dim // MXFP4_BLOCK_SIZE,
                    num_warps=1,
                )
        return (
            q_values.view(-1, self.n_head, self.head_dim // 2),
            q_scales.view(torch.int32).view(-1, self.n_head),
        )


class Ernie5_5MLAAttention(MLAAttention):
    """Sparse MLA layer whose KV cache uses the DSA page size."""

    def get_kv_cache_config(self, vllm_config: VllmConfig):
        cfg = super().get_kv_cache_config(vllm_config)
        spec = _dsa_page_spec(cfg.spec, vllm_config)
        _ernie_log(
            f"kv spec {type(self).__name__}: block={spec.block_size} "
            f"page={spec.page_size_bytes} align={spec.block_stride_alignment} "
            f"dtype={spec.dtype}"
        )
        return dataclasses.replace(cfg, spec=spec)


def _check_sink_backend(head_size: int, kv_cache_dtype: str) -> None:
    if head_size != _DSA_KV_HEAD_SIZE:
        raise RuntimeError(
            f"ERNIE DSA expects head_size {_DSA_KV_HEAD_SIZE}, got {head_size}"
        )
    if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_ds_mla"):
        raise RuntimeError(f"ERNIE DSA: unsupported kv_cache_dtype {kv_cache_dtype!r}")


def _ernie_layer_index(layer) -> int:
    parts = getattr(layer.mla_attn, "layer_name", "").split(".")
    for i, part in enumerate(parts[:-1]):
        if part == "layers":
            try:
                return int(parts[i + 1])
            except ValueError:
                break
    return -1


def _enable_indexer_shardq(layer, vllm_config: VllmConfig) -> None:
    if os.getenv("ERNIE_INDEXER_SHARDQ") != "1":
        return
    parallel = vllm_config.parallel_config
    cudagraph_mode = vllm_config.compilation_config.cudagraph_mode or CUDAGraphMode.NONE
    errors = []
    if not vllm_config.attention_config.sparse_mla_shard_q:
        errors.append("attention_config.sparse_mla_shard_q is false")
    if parallel.tensor_parallel_size <= 1:
        errors.append(f"tensor_parallel_size={parallel.tensor_parallel_size} <= 1")
    if parallel.decode_context_parallel_size != 1:
        errors.append(
            f"decode_context_parallel_size={parallel.decode_context_parallel_size} != 1"
        )
    if parallel.prefill_context_parallel_size != 1:
        errors.append(
            f"prefill_context_parallel_size={parallel.prefill_context_parallel_size} != 1"
        )
    if cudagraph_mode.mixed_mode() == CUDAGraphMode.FULL:
        errors.append("cudagraph mixed_mode is FULL")
    if errors:
        raise RuntimeError(
            "ERNIE_INDEXER_SHARDQ=1 requested but the indexer is ineligible: "
            + "; ".join(errors)
        )
    k_cache = layer.indexer.indexer_op.k_cache
    assert k_cache is layer.indexer.k_cache
    k_cache.use_shardq = k_cache.gather_shardq_topk = True
    _ernie_log("indexer shardq -> token-sharded prefill with top-k gather-back")

    orig_exchange = shardq_ops.exchange_shardq_topk
    if not getattr(orig_exchange, "_ernie_shardq_logged", False):
        exchange_logged = [False]

        def exchange_shardq_topk(*args, **kwargs):
            out = orig_exchange(*args, **kwargs)
            if not exchange_logged[0]:
                prefill_metadata = args[1] if len(args) > 1 else kwargs.get("prefill_metadata")
                split = getattr(prefill_metadata, "shardq_split", None)
                if split is not None:
                    exchange_logged[0] = True
                    _ernie_log(
                        "indexer shardq exchange: "
                        f"num_tokens_per_rank={split.num_tokens_per_rank.tolist()}"
                    )
            return out

        exchange_shardq_topk._ernie_shardq_logged = True
        shardq_ops.exchange_shardq_topk = exchange_shardq_topk


def _dump_topk_if_requested(layer, hidden_states, positions) -> None:
    outdir = os.getenv("ERNIE_DUMP_TOPK")
    if not outdir:
        return
    num_tokens = hidden_states.shape[0] if torch.is_tensor(hidden_states) else 0
    if (
        num_tokens < 1024
        or not torch.is_tensor(positions)
        or get_tensor_model_parallel_rank() != 0
    ):
        return
    outpath = pathlib.Path(outdir)
    outpath.mkdir(parents=True, exist_ok=True)
    idx = _ernie_layer_index(layer)
    counters = getattr(layer, "_ernie_topk_counters", None)
    if counters is None:
        counters = layer._ernie_topk_counters = {}
    counter = counters.get(idx, 0)
    counters[idx] = counter + 1
    torch.save(
        {
            "topk_indices": layer.indexer.topk_indices_buffer[:num_tokens].detach().cpu(),
            "positions": positions[:num_tokens].detach().cpu(),
        },
        outpath / f"L{idx}_s{counter:04d}.pt",
    )


def _apply_ernie_fault(layer, is_hca: bool = False) -> None:
    fault = os.getenv("ERNIE_FAULT", "")
    if not fault:
        return

    def sinks_off(target) -> None:
        if is_hca:
            with torch.no_grad():
                target.attn_sink.fill_(float("-inf"))
        else:
            impl = getattr(getattr(target, "mla_attn", None), "impl", None)
            if getattr(impl, "sinks", None) is not None:
                with torch.no_grad():
                    impl.sinks.fill_(float("-inf"))

    def vha_identity(target) -> None:
        target.vha.forward = lambda o: o

    def gate_open(target) -> None:
        module = target.o_gate
        out_dim = module.weight.shape[0]
        orig_forward = module.forward

        def forward(x, *a, **kw):
            orig_out = orig_forward(x, *a, **kw)
            out = torch.full(
                (x.shape[0], out_dim), 20.0, dtype=x.dtype, device=x.device
            )
            return (out, None) if isinstance(orig_out, tuple) else out

        module.forward = forward

    def dsa_zero(target) -> None:
        def forward(positions, hidden_states, llama_4_scaling=None):
            return torch.zeros_like(hidden_states)

        target.forward = forward

    def indexer_off(target) -> None:
        inner = target.indexer
        orig = inner.forward
        window = 128

        def forward(hidden_states, qr, positions):
            out = orig(hidden_states, qr, positions)
            rows = inner.indexer_op.topk_indices_buffer[: hidden_states.shape[0]]
            rows[:, :-int(window)] = -1
            return out

        inner.forward = forward

    def random_topk(target) -> None:
        indexer = target.indexer
        orig = indexer.forward

        def forward(hidden_states, qr, positions):
            out = orig(hidden_states, qr, positions)
            rows = hidden_states.shape[0]
            buf = indexer.indexer_op.topk_indices_buffer[:rows]
            gen = torch.Generator(device=buf.device).manual_seed(1234)
            rand = torch.randint(
                0, rows, buf.shape, generator=gen, device=buf.device, dtype=buf.dtype
            )
            buf.copy_(rand)
            return out

        indexer.forward = forward

    hooks = {
        "sink_off": sinks_off,
        "vha_off": vha_identity,
        "gate_off": gate_open,
        "dsa_skip": dsa_zero,
        "indexer_off": indexer_off,
        "random_topk": random_topk,
    }
    hook = hooks.get(fault)
    if hook is None:
        _ernie_log(f"unknown ERNIE_FAULT={fault!r}")
        return
    if is_hca and fault not in ("sink_off", "vha_off", "gate_off"):
        return
    hook(layer)


def _replay_ernie_faults() -> None:
    fault = os.getenv("ERNIE_FAULT", "")
    if fault not in ("sink_off", "gate_off", "vha_off"):
        return
    for layer in _DSA_LAYERS:
        _apply_ernie_fault(layer)
    for layer in _HCA_LAYERS:
        _apply_ernie_fault(layer, is_hca=True)
    _ernie_log(f"fault replayed after weight load: {fault}")


class Ernie5_5DSAAttention(nn.Module):
    """MLA layer with a DSA indexer, attention sink, VHA and an output gate."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        swa_topk_buffer: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        _check_attn_tp(config)
        quant_config = vllm_config.quant_config
        # MLAAttention may canonicalize the dtype on the config it is given.
        cache_config = copy.copy(vllm_config.cache_config)
        if (
            os.getenv("ERNIE_DSA_DTYPE_ROUTE", "skip-layers") == "wrapper"
            and cache_config.cache_dtype != "auto"
        ):
            cache_config = dataclasses.replace(cache_config, cache_dtype="auto")
        self.num_heads = config.mla_num_heads
        self.num_local_heads = self.num_heads // get_tensor_model_parallel_world_size()
        self.q_lora_rank = config.mla_q_lora_rank
        self.kv_lora_rank = config.mla_kv_lora_rank
        self.qk_nope_head_dim = config.mla_qk_nope_head_dim
        self.qk_rope_head_dim = config.mla_qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.mla_v_head_dim
        self.window = config.sliding_window

        self.fused_qkv_a_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fused_qkv_a_proj",
            disable_tp=True,
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        # Named like the HCA output projection so one mapper rule covers both.
        self.wo_b = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wo_b",
        )
        self.o_gate = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_gate",
        )
        self.vha = VHAPostMix(self.num_heads)
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=False,
            rope_parameters=config.mla_rope_parameters,
        )
        self.attn_sink = nn.Parameter(
            torch.empty(self.num_local_heads, dtype=torch.float32), requires_grad=False
        )

        _check_sink_backend(
            self.kv_lora_rank + self.qk_rope_head_dim, cache_config.cache_dtype
        )
        # The dense MLA prefill backends cannot apply the sink.
        get_current_vllm_config().attention_config.sparse_mla_force_mqa = True

        self.indexer = Ernie5_5Indexer(
            vllm_config,
            config,
            quant_config,
            cache_config,
            topk_indices_buffer,
            swa_topk_buffer,
            prefix=f"{prefix}.indexer",
        )
        _enable_indexer_shardq(self, vllm_config)
        self.mla_attn = Ernie5_5MLAAttention(
            num_heads=self.num_local_heads,
            scale=self.qk_head_dim**-0.5,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            kv_b_proj=self.kv_b_proj,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_backend=Ernie5_5FlashMLASparseBackend,
            use_sparse=True,
            indexer=self.indexer,
            topk_indices_buffer=swa_topk_buffer,
            sinks=self.attn_sink,
        )

        impl = getattr(self.mla_attn, "impl", None)
        backend = self.mla_attn.attn_backend
        checks = [
            (getattr(backend, "__name__", "") == "Ernie5_5FlashMLASparseBackend", "backend class"),
            (type(impl).__name__ == "Ernie5_5FlashMLASparseImpl", "impl class"),
            (getattr(self.mla_attn, "kv_cache_dtype", None) == "auto", "latent dtype bf16"),
            (getattr(impl, "sinks", None) is self.attn_sink, "sinks is attn_sink"),
        ]
        _DSA_LAYERS.append(self)
        bad = [name for ok, name in checks if not ok]
        if bad:
            raise RuntimeError(f"ERNIE DSA binding check failed: {bad}")
        sinks = getattr(impl, "sinks", None)
        _ernie_log(
            f"impl at layer end id={id(impl)} type={type(impl).__name__} "
            f"sinks={None if sinks is None else 'tensor'} "
            f"dict={sorted(impl.__dict__.keys())[:12]} "
            f"params={sorted(getattr(impl, '_parameters', {}).keys())[:8]} "
            f"mla_id={id(self.mla_attn)}"
        )
        _ernie_log(
            f"dsa layer ok: impl={type(impl).__name__} heads={impl.num_heads} "
            f"head={impl.head_size} latent={self.mla_attn.kv_cache_dtype} "
            f"sinks={None if sinks is None else sinks.numel()} "
            f"sinks_is_attn_sink={getattr(impl, 'sinks', None) is self.attn_sink} "
            f"sink_id={id(getattr(impl, 'sinks', None))} attn_sink_id={id(self.attn_sink)} "
            f"equal={torch.equal(getattr(impl, 'sinks', self.attn_sink), self.attn_sink)}"
        )
        _apply_ernie_fault(self)
        if os.getenv("ERNIE_DUMP_LAYER7") == "1":
            _install_dump_hook(self)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        q_c, kv_lora = self.fused_qkv_a_proj(hidden_states)[0].split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1
        )
        q_c = self.q_a_layernorm(q_c)
        gate = self.o_gate(q_c)
        q = self.q_b_proj(q_c)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        kv_c_normed = self.kv_a_layernorm(kv_c)
        q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
            positions, q[..., self.qk_nope_head_dim :], k_pe.unsqueeze(1)
        )

        attn_out = torch.empty(
            (num_tokens, self.num_local_heads * self.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self._indexer_and_attn(
            hidden_states, q_c, positions, q, kv_c_normed, k_pe, attn_out
        )
        o = self.vha(attn_out.view(num_tokens, self.num_local_heads, self.v_head_dim))
        return self.wo_b(o.flatten(1) * torch.sigmoid(gate))

    @eager_break_during_capture
    def _indexer_and_attn(
        self,
        hidden_states: torch.Tensor,
        q_c: torch.Tensor,
        positions: torch.Tensor,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Indexer, window merge and sparse MLA in one eager segment."""
        num_tokens = hidden_states.shape[0]
        self.indexer(hidden_states, q_c, positions)
        merge_swa_topk(
            self.indexer.indexer_op.topk_indices_buffer[:num_tokens],
            self.indexer.topk_indices_buffer[:num_tokens],
            positions[:num_tokens],
            self.window,
        )
        self.mla_attn.impl.record_logical_topk_ready()  # type: ignore[attr-defined]
        out.copy_(self.mla_attn(q, kv_c_normed, k_pe, output_shape=out.shape))
        _dump_topk_if_requested(self, hidden_states, positions)
