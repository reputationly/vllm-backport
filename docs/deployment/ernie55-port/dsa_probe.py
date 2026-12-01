import json, os, sys
os.environ.setdefault("MASTER_ADDR","127.0.0.1"); os.environ.setdefault("MASTER_PORT","29711")
from vllm.config import VllmConfig, set_current_vllm_config
c0=set_current_vllm_config(VllmConfig()); c0.__enter__()
import vllm.distributed.parallel_state as ps
ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
from vllm.engine.arg_utils import EngineArgs
ea=EngineArgs(model=sys.argv[1], load_format="dummy", max_model_len=256, block_size=256,
              enforce_eager=True, gpu_memory_utilization=0.4)
vc=ea.create_engine_config()
cfg = vc.model_config.hf_config
print("num_hidden_layers:", cfg.num_hidden_layers)
print("compress_ratios len:", len(cfg.compress_ratios))
print("first 10:", cfg.compress_ratios[:10])
print("is_dsa_layer(6,7,8):", [cfg.is_dsa_layer(i) for i in (6,7,8)])
