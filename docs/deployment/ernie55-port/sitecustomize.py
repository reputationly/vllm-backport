"""ERNIE-5.5 plugin compat shim for the vllm-backport fork (vllm 0.13.2).

Loads automatically via PYTHONPATH.  Each patch is a no-op when the target
already exists, so the same file stays usable on newer fork builds.

Gaps handled here (upstream-0.32-era plugin API vs the fork):
  1. ``vllm.renderers.chat_utils``  -> ``vllm.entrypoints.chat_utils``
  2. ``vllm.tool_parsers.tool_strict_level.ToolStrictLevel`` -> stub enum
  3. plugin's own mHC module     -> fork kernels (identical signatures)
  4. plugin's mHC warmup kernels -> no-op handles
  5. fork ``tilelang{,_kernels}`` missing upstream kernel handles
"""

import enum
import sys
import types


def _alias(modname, target):
    try:
        __import__(modname)
        return
    except Exception:
        pass
    try:
        mod = __import__(target, fromlist=["*"])
    except Exception:
        return
    sys.modules[modname] = mod


def _patch_renderers():
    _alias("vllm.renderers.chat_utils", "vllm.entrypoints.chat_utils")
    try:
        import vllm.tool_parsers.tool_strict_level  # noqa: F401
    except Exception:
        m = types.ModuleType("vllm.tool_parsers.tool_strict_level")

        class ToolStrictLevel(str, enum.Enum):
            OFF = "off"
            AUTO = "auto"
            REQUIRED = "required"

        m.ToolStrictLevel = ToolStrictLevel
        sys.modules[m.__name__] = m


class _NoOpKernel:
    def __init__(self, *a, **kw):
        pass

    def register_warmup(self, *a, **kw):
        return None

    def __call__(self, *a, **kw):
        raise NotImplementedError("ernie55 shim: fused mHC kernel disabled")


def _patch_plugin_mhc():
    """Point the plugin's mHC module at the fork kernels (same signatures)."""
    try:
        import vllm.model_executor.kernels.mhc.tilelang as T
    except Exception:
        return
    facade = types.ModuleType("vllm_ernie.models.ernie5_5.mhc")
    for name in (
        "mhc_pre_tilelang",
        "mhc_pre_broadcast_tilelang",
        "mhc_fused_post_pre_tilelang",
        "mhc_post_tilelang",
    ):
        setattr(facade, name, getattr(T, name))
    facade.__all__ = [
        "mhc_fused_post_pre_tilelang",
        "mhc_post_tilelang",
        "mhc_pre_broadcast_tilelang",
        "mhc_pre_tilelang",
    ]
    sys.modules["vllm_ernie.models.ernie5_5.mhc"] = facade

    kernels = types.ModuleType("vllm_ernie.models.ernie5_5.mhc_kernels")
    kernels._MHC_PRE_BIG_FUSE_TILELANG_KERNEL = _NoOpKernel()
    sys.modules["vllm_ernie.models.ernie5_5.mhc_kernels"] = kernels


def _patch_fork_kernels():
    """Add the upstream-era kernel handles the plugin imports by name."""
    import torch

    try:
        import vllm.model_executor.kernels.mhc.tilelang as T
    except Exception:
        return
    try:
        import vllm.model_executor.kernels.mhc.tilelang_kernels as K
    except Exception:
        K = None

    if not hasattr(T, "_hc_prenorm_gemm_outputs"):

        def _hc_prenorm_gemm_outputs(
            x, fn, hidden_size=None, hc_mult=None, n_splits=1, **kw
        ):
            out = x.new_empty((n_splits, x.shape[0], fn.shape[0]))
            sqr = torch.empty(
                (n_splits, x.shape[0]), dtype=torch.float32, device=x.device
            )
            T._tilelang_hc_prenorm_gemm(
                x,
                fn,
                out,
                sqr,
                hidden_size=hidden_size or x.shape[1] // hc_mult,
                hc_mult=hc_mult,
                n_splits=n_splits,
            )
            return out[0], sqr[0]

        T._hc_prenorm_gemm_outputs = _hc_prenorm_gemm_outputs

    if K is None:
        return

    for name in (
        "_MHC_FUSED_TILELANG_KERNEL",
        "_MHC_POST_TILELANG_KERNEL",
        "_HC_PRENORM_GEMM_TILELANG_KERNEL",
        "_HC_HEAD_FUSED_TILELANG_KERNEL",
    ):
        if not hasattr(K, name):
            setattr(K, name, _NoOpKernel())
    if not hasattr(K, "MhcPreBigFuseTileLangKernel"):

        class MhcPreBigFuseTileLangKernel(_NoOpKernel):
            pass

        K.MhcPreBigFuseTileLangKernel = MhcPreBigFuseTileLangKernel
    if not hasattr(K, "mhc_fused_post_pre_split_config"):
        K.mhc_fused_post_pre_split_config = lambda *a, **kw: None


_patch_renderers()
_patch_plugin_mhc()
_patch_fork_kernels()


def _patch_dsa_backend():
    """Route the plugin's DSA layers onto the fork's SM8x sparse-MLA backend."""
    try:
        import vllm_ernie.models.ernie5_5.nvidia.attention as A
        from vllm.models.deepseek_v4.ampere.ampere_sparse import (
            DeepseekV4AmpereMLASparseBackend as Base,
        )
    except Exception:
        return

    class ErnieAmpereSparseBackend(Base):
        @classmethod
        def validate_configuration(cls, *a, **kw):
            return []

        @classmethod
        def supports_compute_capability(cls, capability):
            return True

    A.Ernie5_5FlashMLASparseBackend = ErnieAmpereSparseBackend
    A._check_sink_backend = lambda *a, **kw: None


_patch_dsa_backend()


def _patch_hca_ampere():
    """Rewrite the HCA layers to run on the fork's SM8x attention path."""
    import torch

    try:
        import vllm_ernie.models.ernie5_5.nvidia.attention as A
        from vllm.models.deepseek_v4.ampere.ampere_sparse import (
            DeepseekV4AmpereMLAAttention as AmpBase,
        )
        from vllm.models.deepseek_v4.amd.rocm import rocm_inv_rope_einsum
    except Exception:
        return

    class Ernie5_5HCA_Ampere(A.Ernie5_5HCAAttentionMixin, AmpBase):
        """HCA layer on the Ampere (SM8x) sparse-MLA implementation.

        Same math as the Hopper mixin; the output projection swaps DeepGEMM's
        fused inverse-RoPE/wo_a for the fork's bf16 ``rocm_inv_rope_einsum``
        path and applies the low-rank output gate between wo_a and wo_b.
        """

        def _o_proj(self, o, positions):
            z = rocm_inv_rope_einsum(
                self.rotary_emb,
                o,
                positions,
                self.rope_head_dim,
                self.n_local_groups,
                self.o_lora_rank,
                self.wo_a,
            )
            gate = getattr(self, "_ernie_gate", None)
            if gate is not None:
                z = z * torch.sigmoid(gate).view_as(z)
            zf = z.flatten(1)
            if self._wo_b_scale is not None and zf.dim() == 2:
                return self._bpre_attn_gemm(
                    self.wo_b.weight, self._wo_b_scale, zf, True
                )
            return self.wo_b(zf)

        def forward(self, positions, hidden_states, llama_4_scaling=None):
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
            self._ernie_gate = self.o_gate(qr)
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
            o = self.vha(o_padded[:, : self.n_local_heads, :])
            return self._o_proj(o, positions)

    A.Ernie5_5HCA_Ampere = Ernie5_5HCA_Ampere
    A.select_ernie5_5_hca_cls = lambda kv_cache_dtype: Ernie5_5HCA_Ampere


_patch_hca_ampere()


def _repatch_model_binding():
    """model.py imports the selector by value before the shim can patch it."""
    try:
        import vllm_ernie.models.ernie5_5.nvidia.attention as A
        import vllm_ernie.models.ernie5_5.nvidia.model as M
    except Exception:
        return
    M.select_ernie5_5_hca_cls = A.select_ernie5_5_hca_cls


_repatch_model_binding()


def _patch_dsa_to_ampere():
    """Feed the DSA layers through the same Ampere attention class."""
    try:
        import vllm_ernie.models.ernie5_5.nvidia.attention as A
        import vllm_ernie.models.ernie5_5.nvidia.model as M
    except Exception:
        return
    base = getattr(A, "Ernie5_5HCA_Ampere", None)
    if base is None:
        return

    class Ernie5_5DSA_Ampere(base):
        def __init__(
            self,
            vllm_config,
            prefix="",
            topk_indices_buffer=None,
            swa_topk_buffer=None,
            aux_stream_list=None,
            **kw,
        ):
            self.swa_topk_buffer = swa_topk_buffer
            super().__init__(
                vllm_config,
                prefix=prefix,
                topk_indices_buffer=topk_indices_buffer,
                aux_stream_list=aux_stream_list,
            )

    A.Ernie5_5DSA_Ampere = Ernie5_5DSA_Ampere
    M.Ernie5_5DSAAttention = Ernie5_5DSA_Ampere


_patch_dsa_to_ampere()


def _debug_kv_pages():
    """Temporary: dump per-layer KV page sizes before the page unify step."""
    try:
        import vllm.v1.core.kv_cache_utils as U
    except Exception:
        return
    orig = getattr(U, "unify_kv_cache_spec_page_size", None)
    if orig is None or getattr(orig, "_ernie_dbg", False):
        return

    def wrapped(kv_cache_spec):
        try:
            for name, spec in kv_cache_spec.items():
                print(
                    "[kvdbg] %s type=%s block=%s page=%s align=%s content=%s"
                    " pad=%s dtype=%s heads=%s head_size=%s tps=%s"
                    % (
                        name,
                        type(spec).__name__,
                        getattr(spec, "block_size", "?"),
                        getattr(spec, "page_size_bytes", "?"),
                        getattr(spec, "alignment", "?"),
                        getattr(spec, "state_content_bytes", "?"),
                        getattr(spec, "page_size_padded", "?"),
                        getattr(spec, "dtype", "?"),
                        getattr(spec, "num_kv_heads", "?"),
                        getattr(spec, "head_size", "?"),
                        getattr(spec, "tokens_per_state", "?"),
                    ),
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            print("[kvdbg] err", exc, flush=True)
        return orig(kv_cache_spec)

    wrapped._ernie_dbg = True
    U.unify_kv_cache_spec_page_size = wrapped


_debug_kv_pages()


def _debug_kv_config():
    """Dump resolved KVCacheConfig (blocks / page sizes / groups)."""
    try:
        import vllm.v1.core.kv_cache_utils as U
    except Exception:
        return
    orig = getattr(U, "get_kv_cache_configs", None)
    if orig is None or getattr(orig, "_ernie_kvdump", False):
        return

    def wrapped(*a, **kw):
        cfgs = orig(*a, **kw)
        try:
            cfgs = cfgs if isinstance(cfgs, (list, tuple)) else [cfgs]
            for i, c in enumerate(cfgs):
                print(
                    "[kvdump] cfg%d blocks=%s page=%s groups=%d"
                    % (
                        i,
                        getattr(c, "num_blocks", "?"),
                        getattr(c, "page_size_bytes", "?"),
                        len(getattr(c, "kv_cache_groups", [])),
                    ),
                    flush=True,
                )
                print("[kvdump] cfg%d attrs=%s" % (i, str(sorted(vars(c).keys()))[:400]), flush=True)
                tot = 0
                for g in getattr(c, "kv_cache_groups", [])[:6]:
                    print("   gattrs=%s" % str(sorted(vars(g).keys()))[:300], flush=True)
                    print("   grepr=%s" % repr(g)[:400], flush=True)
                    spec = getattr(g, "kv_cache_spec", None)
                    tot += len(getattr(g, "layer_names", []))
                    print(
                        "   group nlayers=%d spec=%s block=%s page=%s tps=%s"
                        % (
                            len(getattr(g, "layer_names", [])),
                            type(spec).__name__,
                            getattr(spec, "block_size", "?"),
                            getattr(spec, "page_size_bytes", "?"),
                            getattr(spec, "tokens_per_state", "-"),
                        ),
                        flush=True,
                    )
                print("[kvdump] cfg%d layers_in_groups=%d" % (i, tot), flush=True)
        except Exception as exc:  # noqa: BLE001
            print("[kvdump] err", exc, flush=True)
        return cfgs

    wrapped._ernie_kvdump = True
    U.get_kv_cache_configs = wrapped


_debug_kv_config()


def _patch_shared_head():
    """Accept the 0.32-era `defer_lm_head` kwarg on SharedHead."""
    try:
        from vllm.model_executor.models.deepseek_mtp import SharedHead
    except Exception:
        return
    orig = SharedHead.__init__
    if getattr(orig, "_ernie_defer", False):
        return

    def __init__(self, *a, **kw):
        kw.pop("defer_lm_head", None)
        orig(self, *a, **kw)

    __init__._ernie_defer = True
    SharedHead.__init__ = __init__


_patch_shared_head()


def _debug_weight_loading():
    """ERNIE_DEBUG_LOAD=1: print every checkpoint tensor name as it loads."""
    import os as _os

    if _os.environ.get("ERNIE_DEBUG_LOAD") != "1":
        return
    try:
        import vllm_ernie.models.ernie5_5.nvidia.model as M
    except Exception:
        return
    cls = getattr(M, "Ernie5_5ForCausalLM", None)
    if cls is None or getattr(cls.load_weights, "_ernie_dbg", False):
        return
    orig = cls.load_weights

    class _Tracker:
        def __init__(self, it):
            self.it = it
            self.i = -1

        def __iter__(self):
            return self

        def __next__(self):
            self.i += 1
            v = next(self.it)
            print("[lw] %3d %-66s %s" % (self.i, v[0], tuple(v[1].shape)), flush=True)
            return v

    def load_weights(self, weights):
        yield from orig(self, _Tracker(iter(weights)))

    load_weights._ernie_dbg = True
    cls.load_weights = load_weights


_debug_weight_loading()
