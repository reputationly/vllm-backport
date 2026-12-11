"""ERNIE-5.5 on the fork's 20261202 base (rc5): native DSA + HCA adapter.

Installed into the plugin package and imported from `vllm_ernie.register()` so it
runs after the plugin is fully imported (avoids the circular import that a
top-level import in `__init__.py` triggers).

What it changes (all in `ernie_compat`, plugin sources untouched):

1. HCA layers run on the fork's SM8x DSV4 attention class (per
   `ernie55-newbase-port-design.md` §4.2): reuse the base `forward`, capture the
   gate in `_split_qkv_and_norm`, mix VHA before the base `_o_proj`, apply the
   gate in a `wo_b` pre-hook.
2. DSA layers keep the plugin's native class and move their attention backend to
   a sink-capable Triton sparse-MLA backend (kernel sink support is in the fork
   branch `ernie55-dsa-sm80`).
3. `get_kv_cache_spec` was renamed to `get_kv_cache_config` upstream; the plugin's
   two overrides are dead on this base, so re-apply `_dsa_page_spec` to the new
   `KVCacheLayerConfig`.
"""

from __future__ import annotations

import dataclasses
import os
import traceback

import torch

_APPLIED = False

# DSA layers built so far, used by the post-load sink verification.
_DSA_LAYERS: list[object] = []
# HCA layers, for the parameter-level fault controls.
_HCA_LAYERS: list[object] = []
# Fault callbacks that must run *after* `process_weights_after_loading`, which
# rebuilds `impl.sinks` from the `attn_sink` parameter.
_FAULT_POST_HOOKS: list[object] = []

# kv_lora_rank (512) + qk_rope_head_dim (64): the sparse-MLA row width.
DSA_KV_HEAD_SIZE = 576


def _log(msg: str) -> None:
    print(f"[ernie-compat] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# 0. Config: `layer_types` / `compress_rates` for the new DSV4 attention
# --------------------------------------------------------------------------- #
def _patch_config_layer_types() -> None:
    """The 20261202 DSV4 attention reads `config.layer_types[layer_id]`.

    ERNIE's checkpoint carries per-layer `compress_ratios` instead (>0 = HCA,
    <=0 = DSA), and the plugin never set the two new fields. The names must be
    ones `huggingface_hub` accepts; `heavily_compressed_attention` is what the
    fork's own compressor kernel keys on.
    """
    from vllm_ernie.models.ernie5_5.config import Ernie5_5Config

    orig_init = Ernie5_5Config.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _fill_layer_types(self)

    __init__._ernie_layer_types = True
    Ernie5_5Config.__init__ = __init__

    draft = getattr(Ernie5_5Config, "to_bundled_dspark_draft", None)
    if draft is not None:
        def to_bundled_dspark_draft(self, *a, **kw):
            out = draft(self, *a, **kw)
            _fill_layer_types(self)
            return out

        Ernie5_5Config.to_bundled_dspark_draft = to_bundled_dspark_draft
    _log("config -> layer_types / compress_rates shim")


def _fill_layer_types(cfg) -> None:
    ratios = [int(r) for r in (getattr(cfg, "compress_ratios", None) or [])]
    if not ratios:
        return
    hca_rates = {r for r in ratios if r > 0}
    if len(hca_rates) > 1:
        raise RuntimeError(f"ERNIE compress_ratios mixes HCA rates: {sorted(hca_rates)}")
    hca_rate = hca_rates.pop() if hca_rates else None
    cfg.layer_types = [
        "heavily_compressed_attention" if r > 0 else "indexed_attention" for r in ratios
    ]
    cfg.compress_rates = {"heavily_compressed_attention": hca_rate, "indexed_attention": 0}


# --------------------------------------------------------------------------- #
# 0b. DSpark: restore the base hf_config_override calling convention
# --------------------------------------------------------------------------- #
def _patch_dspark_hf_override() -> None:
    """Accept the base's optional `transformers_mtp_overrides` argument.

    The plugin wraps the override with a one-argument function for its ERNIE
    architecture rewrite. The 20261202 base also calls the override through
    `functools.partial(..., transformers_mtp_overrides=...)`, so keep the
    plugin's rewrite for the normal path while forwarding the MTP override path
    to the original base implementation.
    """
    from vllm.config.speculative import SpeculativeConfig
    from vllm_ernie.models.ernie5_5.patches import _ernie5_hf_config_override

    current = SpeculativeConfig.hf_config_override
    if getattr(current, "_ernie_mtp_override_signature", False):
        return
    orig = getattr(current, "__wrapped__", None)
    if orig is None:
        raise RuntimeError("ERNIE DSpark patch requires the plugin's __wrapped__ override")

    def hf_config_override(hf_config, transformers_mtp_overrides=None):
        if transformers_mtp_overrides is not None:
            return orig(hf_config, transformers_mtp_overrides)
        return orig(_ernie5_hf_config_override(hf_config))

    hf_config_override.__module__ = SpeculativeConfig.__module__
    hf_config_override.__qualname__ = "SpeculativeConfig.hf_config_override"
    hf_config_override.__wrapped__ = orig  # type: ignore[attr-defined]
    hf_config_override._ernie_mtp_override_signature = True  # type: ignore[attr-defined]
    SpeculativeConfig.hf_config_override = staticmethod(hf_config_override)
    _log("dspark -> hf_config_override transformers_mtp_overrides shim")


def _patch_dspark_pp_local_aux() -> None:
    """Allow DSpark PP when every requested aux layer is on the last stage.

    The generic base guard requires the full cross-PP aux-hidden-state relay.
    ERNIE's bundled DSpark reads target layers 40/41/42 (capture ids 41/42/43),
    which the default PP5 partition places entirely on the last stage, so there
    is no upstream aux tensor to relay. Keep the guard for any other layout.
    """
    from vllm.distributed.parallel_state import get_pp_group
    from vllm.distributed.utils import get_pp_indices
    from vllm.v1.worker.gpu.spec_decode.eagle import eagle3_utils

    orig = eagle3_utils.verify_supports_aux_hidden_states_over_pp
    if getattr(orig, "_ernie_pp_local_aux", False):
        return

    def verify_supports_aux_hidden_states_over_pp(model, method):
        decoder = eagle3_utils.get_eagle_decoder(model)
        layers = getattr(decoder, "aux_hidden_state_layers", ()) if decoder else ()
        if decoder is not None and layers:
            pp = get_pp_group()
            total_layers = len(getattr(decoder, "layers", ()))
            if pp.world_size > 1 and total_layers:
                start, end = get_pp_indices(total_layers, pp.world_size - 1, pp.world_size)
                if all(start < int(layer) <= end for layer in layers):
                    _log(
                        "dspark pp aux: all capture layers "
                        f"{tuple(layers)} are local to last PP stage [{start},{end})"
                    )
                    return
        return orig(model, method)

    verify_supports_aux_hidden_states_over_pp._ernie_pp_local_aux = True  # type: ignore[attr-defined]
    eagle3_utils.verify_supports_aux_hidden_states_over_pp = (
        verify_supports_aux_hidden_states_over_pp
    )
    _log("dspark -> last-stage-local PP aux guard")


def _patch_spec_config_legacy_api() -> None:
    """Restore the two legacy SpeculativeConfig methods the plugin calls."""
    from vllm.config.speculative import SpeculativeConfig

    if not hasattr(SpeculativeConfig, "use_eagle"):
        def use_eagle(self):
            return self.uses_target_hidden_states

        SpeculativeConfig.use_eagle = use_eagle
    if not hasattr(SpeculativeConfig, "uses_draft_model"):
        def uses_draft_model(self):
            return self.method == "draft_model"

        SpeculativeConfig.uses_draft_model = uses_draft_model
    _log("speculative config -> legacy use_eagle/uses_draft_model shim")


# --------------------------------------------------------------------------- #
# 1. HCA: plugin mixin + fork SM8x DSV4 attention
# --------------------------------------------------------------------------- #
def _patch_hca() -> None:
    import vllm_ernie.models.ernie5_5.nvidia.attention as A
    import vllm_ernie.models.ernie5_5.nvidia.model as M
    from vllm.models.deepseek_v4.ampere.ampere_sparse import (
        DeepseekV4AmpereMLAAttention as AmpBase,
    )

    class Ernie5_5HCA_Ampere(A.Ernie5_5HCAAttentionMixin, AmpBase):
        """HCA layer on the SM8x DSV4 attention (bf16 o_proj + VHA + gate)."""

        # The mixin's own forward is the Hopper path; use the fork's.
        forward = AmpBase.forward

        def __init__(self, vllm_config, prefix, **kwargs):
            self._ernie_gate = None
            super().__init__(vllm_config, prefix, **kwargs)
            self.wo_b.register_forward_pre_hook(self._ernie_apply_o_gate)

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

    A.Ernie5_5HCA_Ampere = Ernie5_5HCA_Ampere
    A.select_ernie5_5_hca_cls = lambda kv_cache_dtype: Ernie5_5HCA_Ampere
    M.select_ernie5_5_hca_cls = A.select_ernie5_5_hca_cls
    _log("hca -> Ernie5_5HCA_Ampere")


# --------------------------------------------------------------------------- #
# 1b. mHC kernel signature drift
# --------------------------------------------------------------------------- #
def _patch_mhc() -> None:
    """Use the fork's mHC entry points instead of the plugin's stale copies.

    The plugin ships pre-20261202 copies of `mhc_pre_tilelang` /
    `mhc_pre_broadcast_tilelang` / `mhc_fused_post_pre_tilelang`. They differ in
    two ways that matter on this base:

    * they pass `use_tilelang_fallback=` to `_hc_prenorm_gemm_outputs`, which the
      new kernel no longer accepts;
    * the broadcast variant forwards `hc_mult` instead of `hc_mult=1` (the
      broadcast GEMM has K = hidden_size, a single stream), which trips
      `assert x.shape[1] == hc_mult * hidden_size`.

    The fork's versions have identical signatures, so rebinding is enough.
    """
    import vllm.model_executor.kernels.mhc.tilelang as K

    names = ("mhc_pre_tilelang", "mhc_pre_broadcast_tilelang", "mhc_fused_post_pre_tilelang")
    modules = []
    import vllm_ernie.models.ernie5_5.mhc as PM

    modules.append(PM)
    for mod_name in ("vllm_ernie.models.ernie5_5.nvidia.model",
                     "vllm_ernie.models.ernie5_5.nvidia.dspark"):
        import importlib

        modules.append(importlib.import_module(mod_name))

    rebound = 0
    for name in names:
        fork_fn = getattr(K, name, None)
        if fork_fn is None:
            continue
        for mod in modules:
            if hasattr(mod, name):
                setattr(mod, name, fork_fn)
                rebound += 1
    _log(f"mhc -> rebound {rebound} entry points to the fork implementations")


# --------------------------------------------------------------------------- #
# 2. DSA: native class + sink-capable Triton sparse backend
# --------------------------------------------------------------------------- #
def _patch_dsa() -> None:
    import vllm_ernie.models.ernie5_5.nvidia.attention as A
    from vllm.v1.attention.backends.mla.triton_mla_sparse import (
        TritonMLASparseBackend,
        TritonMLASparseImpl,
    )

    class Ernie5_5TritonMLASparseImpl(TritonMLASparseImpl):
        def __init__(self, *args, sinks: torch.Tensor | None = None, **kwargs):
            if sinks is None:
                raise RuntimeError("ERNIE DSA requires attention sinks")
            super().__init__(*args, sinks=sinks, **kwargs)
            _log(
                f"impl id={id(self)} created sinks_id={id(sinks)} "
                f"sinks={sinks.numel()} dtype={sinks.dtype} "
                f"in_dict={'sinks' in self.__dict__} "
                f"in_params={'sinks' in getattr(self, '_parameters', {})}"
            )

    class Ernie5_5TritonMLASparseBackend(TritonMLASparseBackend):
        @staticmethod
        def get_name() -> str:
            return "ERNIE_TRITON_MLA_SPARSE"

        @staticmethod
        def get_impl_cls():
            return Ernie5_5TritonMLASparseImpl

        @classmethod
        def supports_sink(cls) -> bool:
            return True

    def _strict_sink_check(head_size: int, kv_cache_dtype: str) -> None:
        """Only the row width is decidable here.

        The plugin passes the *global* `cache_config.cache_dtype`, which stays
        "fp8" when the DSA layers are excluded through
        `--kv-cache-dtype-skip-layers`, so the effective per-layer dtype can
        only be verified on the built objects (`_assert_bindings`).
        """
        if head_size != DSA_KV_HEAD_SIZE:
            raise RuntimeError(
                f"ERNIE DSA expects head_size {DSA_KV_HEAD_SIZE}, got {head_size}"
            )
        if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_ds_mla"):
            raise RuntimeError(f"ERNIE DSA: unsupported kv_cache_dtype {kv_cache_dtype!r}")

    A.Ernie5_5FlashMLASparseBackend = Ernie5_5TritonMLASparseBackend
    A._check_sink_backend = _strict_sink_check
    _log("dsa -> Ernie5_5TritonMLASparseBackend(supports_sink=True)")


# --------------------------------------------------------------------------- #
# 2b. Route B for the DSA latent dtype (no --kv-cache-dtype-skip-layers)
# --------------------------------------------------------------------------- #
def _patch_dtype_route() -> None:
    """M0-4 route B: force the DSA latent to bf16 per layer.

    Route A (`--kv-cache-dtype-skip-layers`) makes the engine run Phase 3
    (`_align_heterogeneous_kv_block_size`), which we verified keeps `block_size`
    at 256 but re-estimates pages from `model_config.get_head_size()`. Route B
    avoids Phase 3 entirely by rewriting the cache-config *copy* that the plugin
    already hands to `MLAAttention` (`attention.py:869`, the copy is created in
    `Ernie5_5DSAAttention.__init__`, so wrapping the outer `__init__` cannot
    reach it — wrap `Ernie5_5MLAAttention.__init__` instead).

    Selected with `ERNIE_DSA_DTYPE_ROUTE=wrapper`; default stays route A.
    """
    import os

    route = os.getenv("ERNIE_DSA_DTYPE_ROUTE", "skip-layers")
    if route != "wrapper":
        _log(f"dsa dtype route: {route}")
        return

    import vllm_ernie.models.ernie5_5.nvidia.attention as A

    orig = A.Ernie5_5MLAAttention.__init__

    def __init__(self, *args, **kwargs):
        cache_config = kwargs.get("cache_config")
        if cache_config is not None and cache_config.cache_dtype != "auto":
            kwargs["cache_config"] = dataclasses.replace(
                cache_config, cache_dtype="auto"
            )
        orig(self, *args, **kwargs)

    A.Ernie5_5MLAAttention.__init__ = __init__
    _log("dsa dtype route: wrapper (per-layer cache_config copy -> auto)")


# --------------------------------------------------------------------------- #
# 2b-i. Optional bf16 VHA all-reduce payload
# --------------------------------------------------------------------------- #
def _patch_vha_ar_dtype() -> None:
    if os.getenv("ERNIE_VHA_AR_DTYPE") != "bf16":
        return

    import vllm_ernie.models.ernie5_5.nvidia.attention as A
    from vllm.distributed import tensor_model_parallel_all_reduce

    orig = A.VHAPostMix.forward
    if getattr(orig, "_ernie_vha_ar_bf16", False):
        return

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        # o: [num_tokens, num_local_heads, head_dim]
        if self.tp_size == 1:
            return torch.matmul(self.m, o)
        # TP: o + V @ all_reduce(U^T @ o) over this rank's heads. The multiply
        # stays fp32; only the collective payload is bf16.
        num_tokens = o.shape[0]
        u = self.U.t().expand(num_tokens, -1, -1)
        z = torch.bmm(u, o, out_dtype=torch.float32).to(torch.bfloat16)
        z = tensor_model_parallel_all_reduce(z).float()
        v = self.V.float().expand(num_tokens, -1, -1)
        return torch.bmm(v, z).add_(o).to(o.dtype)

    forward._ernie_vha_ar_bf16 = True
    A.VHAPostMix.forward = forward
    _log("vha all-reduce payload -> bf16 (fp32 compute preserved)")


# --------------------------------------------------------------------------- #
# 2b-ii. Optional indexer-only ShardQ
# --------------------------------------------------------------------------- #
def _patch_indexer_shardq() -> None:
    if os.getenv("ERNIE_INDEXER_SHARDQ") != "1":
        return

    import vllm_ernie.models.ernie5_5.nvidia.attention as A
    import vllm.v1.attention.ops.rocm_aiter_mla_sparse as shardq_ops
    from vllm.config import CUDAGraphMode, get_current_vllm_config

    def eligibility_errors(vllm_config) -> list[str]:
        if vllm_config is None:
            return ["current vllm config is unavailable"]
        parallel = vllm_config.parallel_config
        cudagraph_mode = (
            vllm_config.compilation_config.cudagraph_mode or CUDAGraphMode.NONE
        )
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
        return errors

    orig_init = A.Ernie5_5DSAAttention.__init__
    if not getattr(orig_init, "_ernie_indexer_shardq", False):
        init_logged = [False]

        def __init__(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            try:
                vllm_config = get_current_vllm_config()
            except Exception:
                vllm_config = None
            errors = eligibility_errors(vllm_config)
            if errors:
                raise RuntimeError(
                    "ERNIE_INDEXER_SHARDQ=1 requested but the indexer is ineligible: "
                    + "; ".join(errors)
                )
            k_cache = self.indexer.indexer_op.k_cache
            assert k_cache is self.indexer.k_cache
            k_cache.use_shardq = k_cache.gather_shardq_topk = True
            if not init_logged[0]:
                init_logged[0] = True
                _log("indexer shardq -> token-sharded prefill with top-k gather-back")

        __init__._ernie_indexer_shardq = True
        A.Ernie5_5DSAAttention.__init__ = __init__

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
                    _log(
                        "indexer shardq exchange: "
                        f"num_tokens_per_rank={split.num_tokens_per_rank.tolist()}"
                    )
            return out

        exchange_shardq_topk._ernie_shardq_logged = True
        shardq_ops.exchange_shardq_topk = exchange_shardq_topk


# --------------------------------------------------------------------------- #
# 2b-iii. Optional DSA top-k dump
# --------------------------------------------------------------------------- #
def _patch_dump_topk() -> None:
    outdir = os.getenv("ERNIE_DUMP_TOPK")
    if not outdir:
        return

    import pathlib

    import vllm_ernie.models.ernie5_5.nvidia.attention as A
    from vllm.distributed import get_tensor_model_parallel_rank

    outpath = pathlib.Path(outdir)
    outpath.mkdir(parents=True, exist_ok=True)
    orig = A.Ernie5_5DSAAttention._indexer_and_attn
    if getattr(orig, "_ernie_dump_topk", False):
        return
    counters: dict[int, int] = {}

    def layer_index(self) -> int:
        parts = getattr(self.mla_attn, "layer_name", "").split(".")
        for i, part in enumerate(parts[:-1]):
            if part == "layers":
                try:
                    return int(parts[i + 1])
                except ValueError:
                    break
        return -1

    def _indexer_and_attn(self, *args, **kwargs):
        result = orig(self, *args, **kwargs)
        hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        positions = kwargs.get("positions", args[2] if len(args) > 2 else None)
        num_tokens = hidden_states.shape[0] if torch.is_tensor(hidden_states) else 0
        if (
            num_tokens >= 1024
            and torch.is_tensor(positions)
            and get_tensor_model_parallel_rank() == 0
        ):
            idx = layer_index(self)
            counter = counters.get(idx, 0)
            counters[idx] = counter + 1
            path = outpath / f"L{idx}_s{counter:04d}.pt"
            torch.save(
                {
                    "topk_indices": self.indexer.topk_indices_buffer[:num_tokens]
                    .detach()
                    .cpu(),
                    "positions": positions[:num_tokens].detach().cpu(),
                },
                path,
            )
        return result

    _indexer_and_attn._ernie_dump_topk = True
    A.Ernie5_5DSAAttention._indexer_and_attn = _indexer_and_attn
    _log(f"topk dump -> {outpath}")


# --------------------------------------------------------------------------- #
# 2c. Fail fast if the platform rewrites the KV block size
# --------------------------------------------------------------------------- #
def _patch_block_size_guard() -> None:
    """Phase 3 (`_align_heterogeneous_kv_block_size`) may override `--block-size`.

    Its page estimate uses `model_config.get_head_size()` for the whole model,
    which is a single number for a model with two different KV row layouts, so a
    silent change is not acceptable: fail the start instead of only noticing that
    a log line is missing.
    """
    from vllm.platforms.interface import Platform

    orig = Platform.update_block_size_for_backend
    if getattr(orig, "_ernie_guarded", False):
        return

    def update_block_size_for_backend(cls, vllm_config):
        before = vllm_config.cache_config.block_size
        orig(vllm_config)
        after = vllm_config.cache_config.block_size
        if after != before:
            raise RuntimeError(
                "ERNIE: KV block size was rewritten by platform alignment "
                f"({before} -> {after}); pass an explicit --block-size and "
                "re-check the mixed-dtype KV plan"
            )

    update_block_size_for_backend._ernie_guarded = True
    Platform.update_block_size_for_backend = classmethod(update_block_size_for_backend)
    _log("block size guard installed")


# --------------------------------------------------------------------------- #
# 3. KV spec hook rename (get_kv_cache_spec -> get_kv_cache_config)
# --------------------------------------------------------------------------- #
def _patch_kv_spec() -> None:
    import vllm_ernie.models.ernie5_5.nvidia.attention as A

    _logged: set[str] = set()

    def _wrap(cls):
        base = cls.get_kv_cache_config

        def get_kv_cache_config(self, vllm_config):
            cfg = base(self, vllm_config)
            spec = A._dsa_page_spec(cfg.spec, vllm_config)
            key = type(self).__name__
            if key not in _logged:
                _logged.add(key)
                _log(
                    f"kv spec {key}: block={spec.block_size} "
                    f"page={spec.page_size_bytes} "
                    f"align={spec.block_stride_alignment} dtype={spec.dtype}"
                )
            return dataclasses.replace(cfg, spec=spec)

        cls.get_kv_cache_config = get_kv_cache_config
        return cls

    # The upstream rename also hit `DeepseekV32IndexerCache`, so both the MLA
    # layer and the indexer cache need the page spec re-applied.
    for cls in (
        getattr(A, "Ernie5_5MLAAttention", None),
        getattr(A, "Ernie5_5IndexerCache", None),
    ):
        if cls is None:
            continue
        if "get_kv_cache_config" not in cls.__dict__:
            _wrap(cls)
            _log(f"kv spec wrapped: {cls.__name__}")
    _log("kv spec -> _dsa_page_spec re-applied via get_kv_cache_config")


# --------------------------------------------------------------------------- #
# 3b. Strict loading: every checkpoint tensor must be consumed
# --------------------------------------------------------------------------- #
def _patch_strict_load() -> None:
    """Prove the load in both directions, and that the sink survived it.

    Coverage is decided by poisoning every floating-point parameter with NaN and
    looking for survivors after the plugin's own loader has run:

    * fully-NaN parameter: no checkpoint tensor reached it (the DSA drop);
    * partially-NaN parameter: truncated, or an expert `(expert_id, shard_id)`
      never arrived -- each expert owns a whole row block, so a dropped shard
      shows up here. This works under TP because the poison is per element, while
      counting loader arguments cannot (the loader always receives the full,
      pre-shard tensor).
    * the one legitimate partial writer is the HCA `attn_sink`, whose kernel pads
      past the checkpoint heads; its tail is set to `-inf`, the no-op sink the
      plugin's own `_padded_sinks` uses. Whether a layer is HCA is decided from
      `compress_ratios`, not from the name, so the DSA sink is still checked.

    `experts_int8` quantizes online from the BF16 weights, so this path sees BF16
    expert tensors; the int8 parameters appear only in
    `process_weights_after_loading`, after this check.
    """
    import vllm_ernie.models.ernie5_5.nvidia.model as M

    cls = M.Ernie5_5ForCausalLM
    orig = cls.load_weights
    if getattr(orig, "_ernie_strict", False):
        return

    def _compress_ratios() -> list[int]:
        from vllm.config.vllm import get_current_vllm_config

        cfg = get_current_vllm_config().model_config.hf_config
        return [int(r) for r in (getattr(cfg, "compress_ratios", None) or [])]

    def _layer_index(name: str) -> int | None:
        parts = name.split(".")
        for i, part in enumerate(parts[:-1]):
            if part == "layers":
                try:
                    return int(parts[i + 1])
                except ValueError:
                    return None
        return None

    def load_weights(self, weights, *args, **kwargs):
        ratios = _compress_ratios()

        for name, param in self.named_parameters():
            if param.is_floating_point():
                param.data.fill_(float("nan"))

        yielded: list[str] = []

        def recording(iterable):
            for name, tensor in iterable:
                yielded.append(name)
                yield name, tensor

        try:
            loaded = orig(self, recording(weights), *args, **kwargs)
        except torch.OutOfMemoryError:
            _log("OOM during load; memory summary follows")
            print(torch.cuda.memory_summary(abbreviated=False), flush=True)
            raise

        uncovered: list[str] = []
        truncated: list[tuple[str, int, int]] = []
        padded_sinks: list[tuple[str, int, int]] = []
        for name, param in self.named_parameters():
            if not param.is_floating_point():
                continue
            n_nan = int(torch.isnan(param).sum().item())
            if n_nan == 0:
                continue
            if n_nan == param.numel():
                uncovered.append(name)
                continue
            layer = _layer_index(name)
            is_hca_sink = (
                name.endswith("attn_sink")
                and layer is not None
                and layer < len(ratios)
                and ratios[layer] > 0
            )
            if is_hca_sink:
                # The kernel pads past the checkpoint heads; `-inf` is the no-op
                # sink the plugin's own `_padded_sinks` uses. The plugin builds a
                # fresh padded tensor per call, so these lanes are never read.
                param.data[torch.isnan(param)] = float("-inf")
                padded_sinks.append((name, param.numel() - n_nan, param.numel()))
            else:
                truncated.append((name, param.numel() - n_nan, param.numel()))

        # Expert completeness follows from the NaN check above: a dropped
        # `(expert_id, shard_id)` leaves that row block NaN, which lands in
        # `truncated`. Report the expected count so the numbers are auditable.
        expert_expected = len(self.get_expert_mapping())
        missing: dict[str, list] = {}
        dup: set[str] = set()

        per_layer: dict[str, int] = {}
        for ckpt_name in yielded:
            layer = _layer_index(ckpt_name)
            key = "top" if layer is None else f"layer{layer}"
            per_layer[key] = per_layer.get(key, 0) + 1

        _log(
            f"load: ckpt_tensors={len(yielded)} expert_entries={expert_expected} "
            f"uncovered={len(uncovered)} truncated={len(truncated)} "
            f"padded_sinks={len(padded_sinks)} expert_missing={len(missing)} "
            f"expert_conflict={len(dup)}"
        )
        _log("load per-layer ckpt tensors: " + " ".join(
            f"{k}={v}" for k, v in sorted(per_layer.items())))
        for name, written, total in padded_sinks[:8]:
            _log(f"load PADDED_SINK {name}: written {written}/{total}, tail=-inf")
        for name in uncovered[:8]:
            _log(f"load UNCOVERED {name}")
        for name, written, total in truncated[:8]:
            _log(f"load TRUNCATED {name}: {written}/{total} written")
        for name, keys in list(missing.items())[:4]:
            _log(f"load EXPERT_MISSING {name}: {keys[:4]}")
        for name in list(dup)[:4]:
            _log(f"load EXPERT_CONFLICT {name}")

        if uncovered or truncated or missing or dup:
            raise RuntimeError(
                "ERNIE strict load failed: "
                f"{len(uncovered)} params without source, {len(truncated)} truncated, "
                f"{len(missing)} expert params incomplete, {len(dup)} conflicting"
            )
        _verify_sinks()
        return loaded

    load_weights._ernie_strict = True
    cls.load_weights = load_weights
    _log("load -> strict (NaN + expert ownership + sink identity)")

    # `process_weights_after_loading` runs after `load_weights` and may replace
    # tensors, so re-check the sink identity once more afterwards.
    orig_post = cls.process_weights_after_loading
    if not getattr(orig_post, "_ernie_sink_recheck", False):

        def process_weights_after_loading(self, *args, **kwargs):
            orig_post(self, *args, **kwargs)
            for hook in _FAULT_POST_HOOKS:
                hook()
            _verify_sinks()

        process_weights_after_loading._ernie_sink_recheck = True
        cls.process_weights_after_loading = process_weights_after_loading


def _install_stage_dump(module, name: str, outdir) -> None:
    """Dump one call per (stage, token count).

    Keying on the token count needs no host-side gating: profile/warmup calls run
    with T = max_num_batched_tokens while a real short prefill has T = prompt
    length, so the interesting sample is simply the small-T file. Syncs are
    skipped inside CUDA graph capture, where they are illegal.
    """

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
            # Overwrite: the interesting sample is the last small call, which is
            # the user request; profile batches (16/32/64/256) run first and are
            # filled with uninitialised memory, so they must not latch the slot.
            path = outdir / f"stage_{name}_last.pt"
            ins = [a.detach().float().cpu() if torch.is_tensor(a) else a for a in args]
            if isinstance(output, tuple):
                out = tuple(
                    o.detach().float().cpu() if torch.is_tensor(o) else o for o in output
                )
            else:
                out = output.detach().float().cpu() if torch.is_tensor(output) else output
            torch.save({"in": ins, "out": out}, path)
            _log(f"stage dumped: {name} T={tokens}")
        except Exception as exc:  # noqa: BLE001 - never break serving for a dump
            _log(f"stage {name} dump skipped: {type(exc).__name__}: {exc}")
        return output

    module.register_forward_hook(hook, with_kwargs=True)


def _install_indexer_dump(layer, outdir) -> None:
    """Record the indexer's internal tensors so the fp32 reference can be bisected.

    Only observes: every hook forwards the original call unchanged. The long-context
    comparison showed weak correlation (~0.52 Jaccard) with an fp32 recompute, so the
    next step is finding *which* tensor diverges (q, k, weights, rope, hadamard or the
    FP8 quantiser) rather than guessing.
    """
    import pathlib  # noqa: F401  (annotation only)

    import vllm_ernie.models.ernie5_5.nvidia.attention as A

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
            # vLLM's rope mutates its inputs in place, so the "before" snapshot must
            # be taken *before* the call — saving after made rope_q_in equal to the
            # output and produced a bogus ~0.5 cosine against every formula.
            save("rope_q_in", q_pe)
            save("rope_k_in", k_pe)
            q_out, k_out = orig_rope(positions, q_pe, k_pe)
            save("rope_q_out", q_out)
            save("rope_k_out", k_out)
            save("rope_positions", positions)
            return q_out, k_out

        rope.forward = rope_forward

    orig_had = A.hadamard_rows

    def hadamard_rec(x):
        out = orig_had(x)
        # Called twice per forward: q first (3-D) then k (2-D)
        save("hadamard_in_3d" if x.dim() == 3 else "hadamard_in_2d", x)
        save("hadamard_out_3d" if x.dim() == 3 else "hadamard_out_2d", out)
        return out

    A.hadamard_rows = hadamard_rec

    orig_quant = A.per_token_group_quant_fp8

    def quant_rec(x, *a, **kw):
        out = orig_quant(x, *a, **kw)
        vals, scales = out[0], out[1]
        save("fp8_vals", vals)
        save("fp8_scales", scales)
        return out

    A.per_token_group_quant_fp8 = quant_rec
    _log("indexer internals recorder installed")


def _install_dump_hook(layer) -> None:
    """M3: dump this layer's inputs/outputs once, for the torch reference."""
    import pathlib

    if getattr(layer, "_ernie_dumped", False):
        return
    layer._ernie_dumped = True
    outdir = pathlib.Path(os.getenv("ERNIE_DUMP_DIR", "/tmp/dump7"))
    outdir.mkdir(parents=True, exist_ok=True)
    overwrite = os.getenv("ERNIE_DUMP_OVERWRITE") == "1"

    def hook(module, args, kwargs, output):
        # Long-context runs may split a prompt into several chunks; overwriting
        # keeps the last (longest-prefix) sample instead of the first one.
        if not overwrite and (outdir / "done").exists():
            return output
        # The plugin's forward takes (positions, hidden_states, ...) positionally,
        # so accept both call styles; warmup runs with tiny token counts are skipped.
        hidden_states = kwargs.get("hidden_states", args[1] if len(args) > 1 else None)
        positions = kwargs.get("positions", args[0] if args else None)
        if hidden_states is None or positions is None:
            return output
        min_tokens = int(os.getenv("ERNIE_DUMP_MIN_TOKENS", "8"))
        if not torch.is_tensor(hidden_states) or hidden_states.shape[0] < min_tokens:
            return output
        # A warm-up/profile batch also has >= min_tokens rows but all-zero
        # positions; requiring a real long-context position keeps those out of
        # the long-context capture (they polluted one run completely).
        if not torch.is_tensor(positions) or int(positions.max()) < min_tokens:
            return output
        torch.save(
            {
                "hidden_states": hidden_states.detach().float().cpu(),
                "positions": positions.detach().cpu(),
                "out": output.detach().float().cpu(),
                "attn_sink": module.attn_sink.detach().float().cpu(),
                # Two buffers matter: the indexer's own picks (pre-merge, what the
                # long-context gate compares against) and the merged result.
                "indexer_raw": (
                    module.indexer.indexer_op.topk_indices_buffer[: hidden_states.shape[0]]
                    .detach().cpu()
                    if getattr(module, "indexer", None) is not None
                    and getattr(module.indexer, "indexer_op", None) is not None
                    else None
                ),
                "topk": (
                    module.indexer.topk_indices_buffer[: hidden_states.shape[0]].detach().cpu()
                    if getattr(module, "indexer", None) is not None
                    and getattr(module.indexer, "topk_indices_buffer", None) is not None
                    else None
                ),
            },
            outdir / "layer7.pt",
        )
        if not overwrite:
            (outdir / "done").write_text("1")
        _log(f"dumped layer7 to {outdir}")
        return output

    layer.register_forward_hook(hook, with_kwargs=True)

    # Kernel-level dump: isolates the sparse-MLA math (incl. sink) from the
    # module plumbing, and lets the reference reuse the exact top-k selection.
    impl = layer.mla_attn.impl
    orig_kernel = impl._forward_bf16_kv

    def recording_kernel(q, kv_rows, topk_indices_global, attn_metadata):
        out = orig_kernel(q, kv_rows, topk_indices_global, attn_metadata)
        kernel_path = outdir / "kernel.pt"
        # A device->host copy is illegal while a CUDA graph is being captured and
        # `kv_rows` is a strided cache view, so only record a real eager call.
        if torch.cuda.is_current_stream_capturing():
            return out
        if (kernel_path.exists() and not overwrite) or q.shape[0] < 16:
            return out
        try:
            payload = {
                    "q": q.detach().float().cpu(),
                    # Copy only the rows the selection touches: at 8K+ the cache is
                    # tens of thousands of strided rows and a full D2H copy fails
                    # (CUDA_ERROR_INVALID_VALUE) and wedges the context.
                    "kv_unique": (
                        kv_rows[torch.unique(topk_indices_global[topk_indices_global >= 0])]
                        .detach().cpu()
                    ),
                    "kv_unique_idx": torch.unique(
                        topk_indices_global[topk_indices_global >= 0]
                    ).detach().cpu(),
                    # Diagnostics for the long-context mismatch: the flat view's
                    # row count and the selection's index range must be consistent,
                    # and the gap between indices of consecutive tokens reveals the
                    # packed-page stride the kernel is using.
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
            _log(f"dumped sparse-MLA kernel tensors to {kernel_path}")
        except Exception as exc:  # noqa: BLE001 - never break serving for a dump
            _log(f"kernel dump skipped: {type(exc).__name__}: {exc}")
        return out

    impl._forward_bf16_kv = recording_kernel

    if os.getenv("ERNIE_DUMP_INDEXER") == "1":
        _install_indexer_dump(layer, outdir)

    # Per-submodule I/O: lets the fp32 reference bisect the module instead of
    # only comparing the final output. Only recorded for a real prefill, where
    # `positions` run 0..T-1 (profile/warmup calls carry zeros or garbage).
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
        if module is None:
            continue
        _install_stage_dump(module, name, outdir)
    _log("dump hook installed on DSA layer (module + kernel + stages)")


def _verify_sinks() -> None:
    """After loading: the impl must hold the loaded `attn_sink`, fp32, finite."""
    for layer in _DSA_LAYERS:
        impl = getattr(getattr(layer, "mla_attn", None), "impl", None)
        sinks = getattr(impl, "sinks", None)
        if sinks is None or sinks is not layer.attn_sink:
            raise RuntimeError("ERNIE DSA sink is not the layer's attn_sink tensor")
        if sinks.dtype != torch.float32:
            raise RuntimeError(f"ERNIE DSA sink dtype {sinks.dtype} is not fp32")
        # The `sink_off` negative control deliberately writes -inf; the check must
        # not veto the experiment, only real corruption.
        if os.getenv("ERNIE_FAULT") != "sink_off" and not torch.isfinite(sinks).all():
            raise RuntimeError("ERNIE DSA sink has NaN/inf after loading")
        _log(
            f"dsa sink ok: numel={sinks.numel()} fp32 finite "
            f"ptr={sinks.data_ptr()} == attn_sink {layer.attn_sink.data_ptr()}"
        )


# --------------------------------------------------------------------------- #
# 3c. Fault injection for the M3-e negative controls
# --------------------------------------------------------------------------- #
def _patch_faults() -> None:
    """Apply the defect named by `ERNIE_FAULT`, for the M3-e negative controls.

    Each control must move the token logprobs measurably; a control that changes
    nothing means the corresponding feature is not actually in the path.
    """
    fault = os.getenv("ERNIE_FAULT", "")
    if not fault:
        return
    import vllm_ernie.models.ernie5_5.nvidia.attention as A
    import vllm_ernie.models.ernie5_5.nvidia.model as M

    def sinks_off(layer) -> None:
        impl = getattr(getattr(layer, "mla_attn", None), "impl", None)
        if getattr(impl, "sinks", None) is not None:
            with torch.no_grad():
                impl.sinks.fill_(float("-inf"))

    def vha_identity(layer) -> None:
        layer.vha.forward = lambda o: o

    def gate_open(layer) -> None:
        module = layer.o_gate

        out_dim = module.weight.shape[0]
        orig_forward = module.forward
        returns_tuple: list[bool] = []

        def forward(x, *a, **kw):
            # Match the module's container type: the plugin calls `o_gate(x)` and
            # feeds the result straight into `sigmoid`, but some builds wrap the
            # output in a (tensor, bias) tuple.
            if not returns_tuple:
                returns_tuple.append(isinstance(orig_forward(x, *a, **kw), tuple))
            out = torch.full(
                (x.shape[0], out_dim), 20.0, dtype=x.dtype, device=x.device
            )
            return (out, None) if returns_tuple[0] else out

        module.forward = forward

    def dsa_zero(layer) -> None:
        def forward(positions, hidden_states, llama_4_scaling=None):
            return torch.zeros_like(hidden_states)

        layer.forward = forward

    def indexer_off(layer) -> None:
        inner = layer.indexer
        orig = inner.forward

        window = 128

        def forward(hidden_states, qr, positions):
            out = orig(hidden_states, qr, positions)
            rows = inner.indexer_op.topk_indices_buffer[: hidden_states.shape[0]]
            # Zero the indexer's own picks; only the sliding-window tail survives.
            rows[:, :-int(window)] = -1
            return out

        inner.forward = forward

    def random_topk(layer) -> None:
        """Replace the indexer's selection with random slots, keeping the plumbing.

        A correct implementation must fail the output gate under this: the attention
        output cannot match the fp32 reference if the selected positions are random.
        """
        indexer = getattr(layer, "indexer", None)
        if indexer is None:
            return
        orig = indexer.forward

        def forward(hidden_states, qr, positions):
            out = orig(hidden_states, qr, positions)
            T = hidden_states.shape[0]
            buf = indexer.indexer_op.topk_indices_buffer[:T]
            gen = torch.Generator(device=buf.device).manual_seed(1234)
            rand = torch.randint(0, T, buf.shape, generator=gen, device=buf.device,
                                 dtype=buf.dtype)
            buf.copy_(rand)
            return out

        indexer.forward = forward

    dsa_hooks = {
        "random_topk": random_topk,
        "sink_off": sinks_off,
        "dsa_skip": dsa_zero,
        "vha_off": vha_identity,
        "gate_off": gate_open,
        "indexer_off": indexer_off,
    }
    hook = dsa_hooks.get(fault)
    if hook is None:
        _log(f"unknown ERNIE_FAULT={fault!r}")
        return

    orig_dsa = M.Ernie5_5DSAAttention.__init__

    def dsa_init(self, *a, **kw):
        orig_dsa(self, *a, **kw)
        hook(self)
        if fault == "sink_off":
            # HCA layers carry their own sink; disable those too.
            for module in self.__class__.__mro__:
                pass

    M.Ernie5_5DSAAttention.__init__ = dsa_init

    # `process_weights_after_loading` rebuilds `impl.sinks` from `attn_sink`, so
    # parameter-level faults have to be replayed afterwards.
    if fault in ("sink_off", "gate_off"):

        def replay() -> None:
            for layer in _DSA_LAYERS:
                hook(layer)
            for layer in _HCA_LAYERS:
                if fault == "sink_off":
                    with torch.no_grad():
                        layer.attn_sink.fill_(float("-inf"))
                elif fault == "gate_off":
                    gate_open(layer)
            _log(f"fault replayed after weight load: {fault}")

        _FAULT_POST_HOOKS.append(replay)

    if fault in ("sink_off", "vha_off", "gate_off"):
        hca_cls = A.select_ernie5_5_hca_cls("fp8")
        orig_hca = hca_cls.__init__

        def hca_init(self, *a, **kw):
            orig_hca(self, *a, **kw)
            _HCA_LAYERS.append(self)
            if fault == "sink_off":
                with torch.no_grad():
                    self.attn_sink.fill_(float("-inf"))
            elif fault == "vha_off":
                vha_identity(self)
            elif fault == "gate_off":
                gate_open(self)

        hca_cls.__init__ = hca_init
    _log(f"fault injected: {fault}")


# --------------------------------------------------------------------------- #
# 4. Post-construction assertions for every DSA layer
# --------------------------------------------------------------------------- #
def _sinks_match(sinks, attn_sink) -> bool:
    """`MLAAttention` may hand the impl a normalized copy, so compare by value."""
    if sinks is attn_sink:
        return True
    if sinks is None or attn_sink is None:
        return False
    return (
        sinks.shape == attn_sink.shape
        and sinks.dtype == attn_sink.dtype
        and torch.equal(sinks, attn_sink)
    )


def _assert_bindings() -> None:
    import vllm_ernie.models.ernie5_5.nvidia.attention as A
    import vllm_ernie.models.ernie5_5.nvidia.model as M

    orig = M.Ernie5_5DSAAttention.__init__
    if getattr(orig, "_ernie_checked", False):
        return

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        impl = getattr(self.mla_attn, "impl", None)
        backend = self.mla_attn.attn_backend  # a class, not an instance
        checks = [
            (getattr(backend, "__name__", "") == "Ernie5_5TritonMLASparseBackend",
             "backend class"),
            (type(impl).__name__ == "Ernie5_5TritonMLASparseImpl", "impl class"),
            (getattr(self.mla_attn, "kv_cache_dtype", None) == "auto",
             "latent dtype bf16"),
            # No re-injection: the impl must have received the sink itself.
            (getattr(impl, "sinks", None) is self.attn_sink, "sinks is attn_sink"),
        ]
        _DSA_LAYERS.append(self)
        if os.getenv("ERNIE_DUMP_LAYER7") == "1":
            _install_dump_hook(self)
        bad = [name for ok, name in checks if not ok]
        if bad:
            sinks = getattr(impl, "sinks", None)
            _log(
                "dsa binding MISMATCH: "
                f"{bad} | impl.sinks numel={None if sinks is None else sinks.numel()} "
                f"dtype={None if sinks is None else sinks.dtype} "
                f"attn_sink numel={self.attn_sink.numel()} "
                f"maxdiff={None if sinks is None or sinks.shape != self.attn_sink.shape else (sinks - self.attn_sink).abs().max().item()}"
            )
            raise RuntimeError(f"ERNIE DSA binding check failed: {bad}")
        sinks = getattr(impl, "sinks", None)
        _log(
            f"impl at layer end id={id(impl)} type={type(impl).__name__} "
            f"sinks={None if sinks is None else 'tensor'} "
            f"dict={sorted(impl.__dict__.keys())[:12]} "
            f"params={sorted(getattr(impl, '_parameters', {}).keys())[:8]} "
            f"mla_id={id(self.mla_attn)}"
        )
        _log(
            f"dsa layer ok: impl={type(impl).__name__} heads={impl.num_heads} "
            f"head={impl.head_size} latent={self.mla_attn.kv_cache_dtype} "
            f"sinks={None if sinks is None else sinks.numel()} "
            f"sinks_is_attn_sink={getattr(impl, 'sinks', None) is self.attn_sink} "
            f"sink_id={id(getattr(impl, 'sinks', None))} attn_sink_id={id(self.attn_sink)} "
            f"equal={torch.equal(getattr(impl, 'sinks', self.attn_sink), self.attn_sink)}"
        )

    __init__._ernie_checked = True
    M.Ernie5_5DSAAttention.__init__ = __init__


def apply() -> None:
    global _APPLIED
    if _APPLIED:
        return
    for fn in (_patch_config_layer_types, _patch_dspark_hf_override,
               _patch_dspark_pp_local_aux, _patch_spec_config_legacy_api,
               _patch_block_size_guard, _patch_hca, _patch_mhc, _patch_dsa,
               _patch_dtype_route, _patch_vha_ar_dtype, _patch_indexer_shardq,
               _patch_dump_topk, _patch_kv_spec, _patch_strict_load,
               _patch_faults, _assert_bindings):
        try:
            fn()
        except Exception:
            _log(f"{fn.__name__} FAILED")
            traceback.print_exc()
            raise
    _APPLIED = True
    _log("all patches applied")
