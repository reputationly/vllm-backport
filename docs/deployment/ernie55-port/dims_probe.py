"""Print ct layer dims for merged vs plain linear layers."""
import os
import sys

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29691")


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

    for name, mod in m.named_modules():
        if name.endswith(("gate_up_proj", "down_proj")) and ".1." in name:
            print(name, type(mod).__name__,
                  "in_pp=", getattr(mod, "input_size_per_partition", None),
                  "out_pp=", getattr(mod, "output_size_per_partition", None),
                  "out_splits=", getattr(mod, "output_partition_sizes", None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
