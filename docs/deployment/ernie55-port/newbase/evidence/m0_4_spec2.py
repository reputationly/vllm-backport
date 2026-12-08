"""M0-4 路线A（spec 级）：用最小 stub config 复现 Phase 3 与 unify 的行为，不需要加载模型。"""
import dataclasses, math, types, torch
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, ManagerConfig
from vllm.v1.core.kv_cache_planning import unify_kv_cache_spec_page_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.attention.backends.mla.triton_mla_sparse import TritonMLASparseBackend

HEAD = 576          # kv_lora 512 + rope 64（DSA）；HCA 同为 576
VOCAB = 201216

def mk(block, dtype, head=HEAD):
    return AttentionSpec(block_size=block, num_kv_heads=1, head_size=head,
                         head_size_v=0, dtype=dtype, tokens_per_state=1)

def stub(block=256, cache_dtype="fp8", skip=("7",)):
    cc = types.SimpleNamespace(
        block_size=block, cache_dtype=cache_dtype,
        kv_cache_dtype_skip_layers=list(skip),
        skip_page_size_padded=None, mamba_page_size_padded=None,
    )
    mc = types.SimpleNamespace(
        is_hybrid=False, dtype=torch.bfloat16,
        get_head_size=lambda: HEAD,
        get_num_kv_heads=lambda p: 1,
    )
    pc = types.SimpleNamespace(tensor_parallel_size=4, pipeline_parallel_size=1)
    return types.SimpleNamespace(cache_config=cc, model_config=mc, parallel_config=pc)

print("=== 基础 page 估算（block=256 主层 / DSA block=64）===")
hca256 = mk(256, torch.uint8)
dsa64  = dataclasses.replace(mk(64, torch.bfloat16),
                             block_stride_alignment=math.lcm(512, 1024, 1152))
idx64  = mk(64, torch.uint8, head=132)
print(f"  HCA fp8   block256 page={hca256.page_size_bytes:>8,}")
print(f"  DSA bf16  block64  page={dsa64.page_size_bytes:>8,}  (alignment={dsa64.block_stride_alignment})")
print(f"  indexer   block64  page={idx64.page_size_bytes:>8,}")

print("\n=== 路线A：skip-layers 触发 Phase 3 ===")
cfgA = stub()
before = cfgA.cache_config.block_size
try:
    current_platform._align_heterogeneous_kv_block_size(cfgA, TritonMLASparseBackend)
    print(f"  Phase3 OK: block_size {before} -> {cfgA.cache_config.block_size}"
          f"  skip_page_size_padded={cfgA.cache_config.skip_page_size_padded}")
except Exception as e:
    print("  Phase3 抛错:", type(e).__name__, str(e)[:220])

print("\n=== unify（HCA fp8 + DSA bf16 + indexer）===")
layers = {
  "layers.0.attn": KVCacheLayerConfig(manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), spec=mk(cfgA.cache_config.block_size, torch.uint8)),
  "layers.7.attn": KVCacheLayerConfig(manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), spec=dsa64),
  "layers.7.indexer": KVCacheLayerConfig(manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), spec=idx64),
}
try:
    out = unify_kv_cache_spec_page_size(layers)
    print("  unify OK:")
    for n, lc in out.items():
        print(f"    {n:20s} block={lc.spec.block_size:4d} page={lc.spec.page_size_bytes:,}")
except NotImplementedError as e:
    print("  NotImplementedError ->", str(e)[:180])
    print("  ⇒ 走 full-allocation 兜底（KV 容量/碎片需重新评估）")

print("\n=== 路线B：不设 skip-layers（wrapper 改副本）→ Phase 3 不触发 ===")
cfgB = stub(skip=())
current_platform._align_heterogeneous_kv_block_size(cfgB, TritonMLASparseBackend)
print(f"  block_size = {cfgB.cache_config.block_size}（未被改动）")
