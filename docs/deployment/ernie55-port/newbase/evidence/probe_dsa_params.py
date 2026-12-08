"""打印切片模型里第 7 层 DSA 的参数名，定位 indexer.k_norm 的实际注册路径。"""
import os
os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29521")
import vllm.plugins as P; P.load_general_plugins()
from vllm.engine.arg_utils import EngineArgs
from vllm.config.vllm import set_current_vllm_config
from vllm.distributed.parallel_state import init_distributed_environment, initialize_model_parallel

ea = EngineArgs(model="/root/Models/ERNIE-5.5-Slice8", trust_remote_code=True, dtype="bfloat16",
                tensor_parallel_size=1, pipeline_parallel_size=1, max_model_len=2048,
                kv_cache_dtype="fp8", block_size=256, gpu_memory_utilization=0.5)
cfg = ea.create_engine_config()
init_distributed_environment(world_size=1, rank=0, local_rank=0,
                             distributed_init_method="tcp://127.0.0.1:29521")
import vllm_ernie.models.ernie5_5.nvidia.model as M
with set_current_vllm_config(cfg):
    initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    layer = M.Ernie5_5DSAAttention(cfg, prefix="model.layers.7.attn")
names = [n for n, _ in layer.named_parameters()]
print("总参数数:", len(names))
print("\n含 indexer 的参数:")
for n in names:
    if "indexer" in n:
        print("  ", n)
print("\n含 k_norm 的参数:")
for n in names:
    if "k_norm" in n:
        print("  ", n)
