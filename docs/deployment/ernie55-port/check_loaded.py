"""Verify the loaded expert params equal the artifact tensors (no forward needed)."""

import json
import os
import sys

import torch
from safetensors import safe_open

TINY = "/tmp/tiny_mixed.json"


def main() -> int:
    art = sys.argv[1]
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29631")

    from vllm.config import VllmConfig, set_current_vllm_config

    ctx0 = set_current_vllm_config(VllmConfig())
    ctx0.__enter__()

    import vllm.distributed.parallel_state as ps

    ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
    ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)

    from vllm.engine.arg_utils import EngineArgs

    ea = EngineArgs(model=art, load_format="auto",
                    max_model_len=512, block_size=256, enforce_eager=True, gpu_memory_utilization=0.35)
    vc = ea.create_engine_config()
    ctx = set_current_vllm_config(vc)
    ctx.__enter__()

    from vllm.model_executor.model_loader.utils import initialize_model

    m = initialize_model(vllm_config=vc)

    idx = json.load(open(os.path.join(art, "model.safetensors.index.json")))["weight_map"]
    for k, v in m.named_parameters():
        if "routed_experts" in k and ".1." in k:
            print("PARAM", k.split("ffn.")[-1], tuple(v.shape), v.dtype)
    for name in (
        "model.layers.1.block_sparse_moe.experts.routed_experts.w13_weight_packed",
        "model.layers.1.block_sparse_moe.experts.routed_experts.w13_weight_scale",
    ):
        with safe_open(os.path.join(art, idx[name]), framework="pt") as f:
            ref = f.get_tensor(name)
        key = name.replace("model.layers.1.block_sparse_moe.", "model.layers.1.").replace(
            ".experts.routed_experts.", ".ffn.experts.routed_experts."
        ).replace("model.layers.1.ffn", "model.layers.1.ffn")
        # 直接按模型参数名查找
        params = dict(m.named_parameters())
        cand = [k for k in params if k.endswith("w13_weight_packed") and ".1." in k]
        print("param candidates:", cand[:3])
        if not cand:
            continue
        got = params[cand[0]].detach().float().cpu()
        r = ref.float()
        print(f"{name.split('.')[-1]}: ref{tuple(r.shape)} got{tuple(got.shape)} "
              f"equal={bool(torch.equal(got, r))} max_abs={float((got - r).abs().max()):.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
