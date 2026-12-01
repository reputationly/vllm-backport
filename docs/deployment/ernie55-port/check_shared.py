"""Check whether shared_experts params are actually loaded (non-zero, finite)."""

import os
import sys

import torch

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29641")


def main() -> int:
    art = sys.argv[1]
    from vllm.config import VllmConfig, set_current_vllm_config

    ctx0 = set_current_vllm_config(VllmConfig())
    ctx0.__enter__()
    import vllm.distributed.parallel_state as ps

    ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
    ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)

    from vllm.engine.arg_utils import EngineArgs

    ea = EngineArgs(model=art, load_format="auto", max_model_len=512, block_size=256,
                    enforce_eager=True, gpu_memory_utilization=0.35)
    vc = ea.create_engine_config()
    ctx = set_current_vllm_config(vc)
    ctx.__enter__()
    from vllm.model_executor.model_loader.utils import initialize_model

    m = initialize_model(vllm_config=vc)
    for k, v in m.named_parameters():
        if ".1." in k and ("shared_experts" in k or "routed_experts" in k):
            t = v.detach().float()
            print(f"{k.split('ffn.')[-1]:52s} {tuple(v.shape)} "
                  f"absmax={t.abs().max().item():.3e} zeros={int((t == 0).sum())}/{t.numel()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
