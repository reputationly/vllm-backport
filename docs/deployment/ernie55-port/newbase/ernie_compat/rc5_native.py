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
                f"impl id={id(self)} created sinks={sinks.numel()} "
                f"dtype={sinks.dtype} in_dict={'sinks' in self.__dict__} "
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
    """Prove both directions of the load, and that the sink survived it.

    * wrap every parameter's `weight_loader` and count the elements it writes:
      zero calls = the checkpoint tensor had no destination, fewer elements than
      `numel()` = truncation. Covers int8/int32 params (`experts_int8` in M4),
      which NaN poisoning cannot.
    * count iterator tensors vs loader invocations so a silently dropped
      checkpoint tensor (the old `indexer.*` failure) shows up.
    * float params are also NaN-poisoned; the poisoning is undone afterwards so
      no NaN stays in the allowlisted partial writers (HCA `attn_sink` padding,
      `hc_*_scale` shards).
    """
    import vllm_ernie.models.ernie5_5.nvidia.model as M

    cls = M.Ernie5_5ForCausalLM
    orig = cls.load_weights
    if getattr(orig, "_ernie_strict", False):
        return

    _PARTIAL_OK = ("hc_attn_scale", "hc_ffn_scale", "hc_res_scale")

    def _is_partial_writer(name: str) -> bool:
        """HCA pads `attn_sink` past the local heads; the hc scales take a shard."""
        if any(p in name for p in _PARTIAL_OK):
            return True
        if name.endswith("attn_sink") and ".attn." in name:
            return True
        # The plugin writes these with a direct `param.data[...].copy_()`
        # (per-head squeeze / per-EP rows), never through `weight_loader`.
        return name.endswith("ffn.gate.weight")

    def load_weights(self, weights, *args, **kwargs):
        counters: dict[str, list[int]] = {}
        originals: dict[str, object] = {}
        for name, param in self.named_parameters():
            loader = getattr(param, "weight_loader", None)
            if loader is None:
                continue
            originals[name] = loader
            counter = [0]
            counters[name] = counter

            def wrapper(
                param, loaded_weight, *a, _loader=loader, _c=counter, **kw
            ):
                _c[0] += int(loaded_weight.numel())
                return _loader(param, loaded_weight, *a, **kw)

            param.weight_loader = wrapper

        # Only the allowlisted partial writers need their pre-load value back, so
        # only those are cloned: cloning every parameter would double the model
        # on device and OOM.
        backups: dict[str, torch.Tensor] = {}
        for name, param in self.named_parameters():
            if not param.is_floating_point():
                continue
            if _is_partial_writer(name):
                backups[name] = param.data.clone()
            param.data.fill_(float("nan"))

        yielded: list[str] = []

        def recording(iterable):
            for name, tensor in iterable:
                yielded.append(name)
                yield name, tensor

        loaded = orig(self, recording(weights), *args, **kwargs)

        uncovered, truncated = [], []
        for name, param in self.named_parameters():
            if name not in originals:
                continue
            written = counters.get(name, [0])[0]
            partial_ok = _is_partial_writer(name)
            if param.is_floating_point():
                # Float: NaN is authoritative, because some tensors are written
                # with a direct copy_ that never reaches `weight_loader`.
                n_nan = int(torch.isnan(param).sum().item())
                if n_nan == param.numel():
                    uncovered.append(name)
                elif n_nan and not partial_ok:
                    truncated.append((name, param.numel() - n_nan, param.numel()))
                if n_nan and name in backups:
                    param.data.copy_(backups[name])  # leave no NaN behind
            else:
                # Integer (int8 experts and their scales): count loader writes.
                if written == 0:
                    uncovered.append(name)
                elif written < param.numel() and not partial_ok:
                    truncated.append((name, written, param.numel()))

        per_layer: dict[str, int] = {}
        for ckpt_name in yielded:
            parts = ckpt_name.split(".")
            key = "top"
            for i, part in enumerate(parts[:-1]):
                if part == "layers":
                    key = f"layer{parts[i + 1]}"
                    break
            per_layer[key] = per_layer.get(key, 0) + 1
        if os.getenv("ERNIE_DEBUG_LOAD") == "1":
            sink_ckpt = [n for n in yielded if n.endswith("attn_sink")]
            _log(f"debug: ckpt attn_sink tensors={len(sink_ckpt)} e.g. {sink_ckpt[:2]}")
            for name, param in self.named_parameters():
                if "layers.0.attn.attn_sink" in name or "layers.7.attn.attn_sink" in name:
                    n_nan = int(torch.isnan(param).sum().item())
                    _log(f"debug: {name} numel={param.numel()} nan={n_nan} "
                         f"head={param.data.flatten()[:3].tolist()}")
        _log(
            f"load: ckpt_tensors={len(yielded)} params={len(originals)} "
            f"uncovered={len(uncovered)} truncated={len(truncated)} "
           
        )
        _log("load per-layer ckpt tensors: " + " ".join(
            f"{k}={v}" for k, v in sorted(per_layer.items())))
        for name in uncovered[:8]:
            _log(f"load UNCOVERED {name}")
        for name, written, total in truncated[:8]:
            _log(f"load TRUNCATED {name}: {written}/{total} elements")
        if uncovered or truncated:
            raise RuntimeError(
                "ERNIE strict load failed: "
                f"{len(uncovered)} params with no checkpoint source, "
                f"{len(truncated)} truncated"
            )
        _verify_sinks()
        return loaded

    load_weights._ernie_strict = True
    cls.load_weights = load_weights
    _log("load -> strict (weight_loader coverage + NaN poison + sink identity)")


def _verify_sinks() -> None:
    """After loading: the impl must hold the loaded `attn_sink`, fp32, finite."""
    for layer in _DSA_LAYERS:
        impl = getattr(getattr(layer, "mla_attn", None), "impl", None)
        sinks = getattr(impl, "sinks", None)
        if sinks is None or sinks is not layer.attn_sink:
            raise RuntimeError("ERNIE DSA sink is not the layer's attn_sink tensor")
        if sinks.dtype != torch.float32:
            raise RuntimeError(f"ERNIE DSA sink dtype {sinks.dtype} is not fp32")
        if not torch.isfinite(sinks).all():
            raise RuntimeError("ERNIE DSA sink has NaN/inf after loading")
        _log(
            f"dsa sink ok: numel={sinks.numel()} fp32 finite "
            f"ptr={sinks.data_ptr()} == attn_sink {layer.attn_sink.data_ptr()}"
        )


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
            f"sinks_is_attn_sink={getattr(impl, 'sinks', None) is self.attn_sink}"
        )

    __init__._ernie_checked = True
    M.Ernie5_5DSAAttention.__init__ = __init__


def apply() -> None:
    global _APPLIED
    if _APPLIED:
        return
    for fn in (_patch_config_layer_types, _patch_hca, _patch_mhc, _patch_dsa,
               _patch_dtype_route, _patch_kv_spec, _patch_strict_load,
               _assert_bindings):
        try:
            fn()
        except Exception:
            _log(f"{fn.__name__} FAILED")
            traceback.print_exc()
            raise
    _APPLIED = True
    _log("all patches applied")
