"""Layer-level A/B: quantized vs BF16 MoE block output for the same layer.

两边的非专家部分都是 bf16，只有专家是量化/未量化之差，因此 `ffn` 输出的差异
直接反映专家权重与 kernel 的正确性。
"""

import json
import os
import sys

import torch

TINY = "/tmp/tiny_mixed.json"


def build(path):
    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs

    ea = EngineArgs(
        model=path, load_format="auto", hf_overrides=json.load(open(TINY)),
        max_model_len=512, block_size=256, enforce_eager=True, gpu_memory_utilization=0.35,
        dtype="bfloat16",
    )
    vc = ea.create_engine_config()
    ctx = set_current_vllm_config(vc)
    ctx.__enter__()
    from vllm.model_executor.model_loader.utils import initialize_model

    m = initialize_model(vllm_config=vc)
    return m, ctx


def main() -> int:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29611")

    import vllm.distributed.parallel_state as ps

    ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
    ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)

    q, ctx_q = build(sys.argv[1] if len(sys.argv) > 1 else "/w4a16/r6")
    b, ctx_b = build("/w4a16/bf16_4")

    torch.manual_seed(0)
    x = (torch.randn(4, 2048, device="cuda") * 0.05).to(torch.bfloat16)

    with torch.no_grad():
        qa = q.model.layers[1].attn(x)
        ba = b.model.layers[1].attn(x)
        qf = q.model.layers[1].ffn(x)
        bf = b.model.layers[1].ffn(x)

    for name, u, v in (("attn", qa, ba), ("ffn", qf, bf)):
        d = (u.float() - v.float()).abs()
        denom = v.float().abs().mean().clamp_min(1e-6)
        print(f"{name}: max_abs={d.max().item():.4e} mean_abs={d.mean().item():.4e} "
              f"rel={d.mean().item()/denom.item():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
