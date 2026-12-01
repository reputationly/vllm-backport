"""Check whether the Marlin repack ran: shape after load tells us directly."""
import os
import sys

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29681")


def main() -> int:
    art = sys.argv[1]
    from vllm.config import VllmConfig, set_current_vllm_config
    c0 = set_current_vllm_config(VllmConfig()); c0.__enter__()
    import vllm.distributed.parallel_state as ps
    ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
    ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    from vllm.engine.arg_utils import EngineArgs
    ea = EngineArgs(model=art, load_format="auto", max_model_len=512, block_size=256,
                    enforce_eager=True, gpu_memory_utilization=0.45)
    vc = ea.create_engine_config()
    ctx = set_current_vllm_config(vc); ctx.__enter__()
    from vllm.model_executor.model_loader import get_model_loader
    m = get_model_loader(vc.load_config).load_model(vllm_config=vc, model_config=vc.model_config)
    lin = m.model.layers[1].ffn.shared_experts.gate_up_proj
    try:
        cfg = lin.quant_method.kernel.config
        print("KERNELCFG", type(cfg).__name__, "full=", cfg.full_weight_shape,
              "partition=", cfg.partition_weight_shape, "group=", cfg.group_size)
    except Exception as e:
        print("KERNELCFG unavailable:", type(e).__name__, e)
    for k, v in m.named_parameters():
        if ".1." in k and "shared_experts" in k:
            print("PARAM", k.split("ffn.")[-1], tuple(v.shape))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
