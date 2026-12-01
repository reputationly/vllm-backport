import os
import sys

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29651")
from vllm.config import VllmConfig, set_current_vllm_config

_c0 = set_current_vllm_config(VllmConfig())
_c0.__enter__()
import vllm.distributed.parallel_state as ps

ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
from vllm.engine.arg_utils import EngineArgs

ea = EngineArgs(model=sys.argv[1], load_format="auto", max_model_len=512, block_size=256,
                enforce_eager=True, gpu_memory_utilization=0.35)
vc = ea.create_engine_config()
ctx = set_current_vllm_config(vc)
ctx.__enter__()
from vllm.model_executor.model_loader.utils import initialize_model

m = initialize_model(vllm_config=vc)
print("outer type:", type(m).__module__ + "." + type(m).__name__)
print("outer load_weights:", getattr(m.load_weights, "__qualname__", None),
      getattr(m.load_weights, "__module__", None))
print("inner type:", type(m.model).__module__ + "." + type(m.model).__name__)
print("inner load_weights:", getattr(m.model.load_weights, "__qualname__", None))
