import ernie_compat
ernie_compat.register()
from vllm_ernie.models.ernie5_5.nvidia.model import ernie5_5_mapper as M
tests = [
    "model.layers.7.self_attn.q_a_layernorm.weight",
    "model.layers.7.self_attn.kv_a_layernorm.weight",
    "model.layers.6.self_attn.q_layernorm.weight",
    "model.layers.7.self_attn.core_attention.indexer.k_norm.weight",
    "model.layers.1.block_sparse_moe.experts.routed_experts.w13_weight_packed",
    "model.layers.1.block_sparse_moe.experts.0.w1.weight",
]
for t in tests:
    print(f"{t:70s} -> {M._map_name(t)}")
