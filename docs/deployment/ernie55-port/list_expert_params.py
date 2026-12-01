import json, os
import torch

TINY = "/tmp/tiny_mixed.json"
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29595")
from vllm.config import set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs

ea = EngineArgs(model="/w4a16/sym4", load_format="dummy", hf_overrides=json.load(open(TINY)),
                max_model_len=1024, block_size=256, enforce_eager=True, gpu_memory_utilization=0.30)
vc = ea.create_engine_config()
ctx = set_current_vllm_config(vc)
ctx.__enter__()
import vllm.distributed.parallel_state as ps
ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
ps.initialize_model_parallel(tensor_model_parallel_size=1)
from vllm.model_executor.model_loader.utils import initialize_model
m = initialize_model(vllm_config=vc)
for n, p in m.named_parameters():
    if "experts" in n and "layer" in n and (".1." in n or "layers.1." in n):
        print(n, tuple(p.shape), p.dtype)
