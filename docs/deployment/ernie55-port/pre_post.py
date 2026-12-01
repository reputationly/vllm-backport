"""Compare expert params right after load_weights (pre) vs after processing (post)."""

import os
import sys

import torch

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29661")


def report(tag, m):
    for k, v in m.named_parameters():
        if ".1." in k and ("experts" in k) and ("scale" in k or "packed" in k):
            t = v.detach().float()
            print(f"[{tag}] {k.split('ffn.')[-1]:48s} {tuple(v.shape)} absmax={t.abs().max().item():.3e}")


def main() -> int:
    art = sys.argv[1]
    from vllm.config import VllmConfig, set_current_vllm_config

    c0 = set_current_vllm_config(VllmConfig())
    c0.__enter__()
    import vllm.distributed.parallel_state as ps

    ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
    ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)

    from vllm.engine.arg_utils import EngineArgs

    ea = EngineArgs(model=art, load_format="auto", max_model_len=512, block_size=256,
                    enforce_eager=True, gpu_memory_utilization=0.35)
    vc = ea.create_engine_config()
    ctx = set_current_vllm_config(vc)
    ctx.__enter__()

    from vllm.model_executor.model_loader import get_model_loader
    from vllm.model_executor.model_loader.utils import initialize_model

    m = initialize_model(vllm_config=vc)
    loader = get_model_loader(vc.load_config)
    loader.load_weights(m, vc.model_config)
    report("pre", m)
    m.process_weights_after_loading() if hasattr(m, "process_weights_after_loading") else None
    report("post", m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
