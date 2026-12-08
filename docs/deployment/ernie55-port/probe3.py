"""在 set_current_vllm_config 上下文里构造 DSA/HCA 层，打印参数名与形状。"""
import os
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29512")
import vllm.plugins as P
P.load_general_plugins()

from vllm.engine.arg_utils import EngineArgs
from vllm.config.vllm import set_current_vllm_config
from vllm.distributed.parallel_state import (
    init_distributed_environment, initialize_model_parallel,
)

ea = EngineArgs(model="/root/Models/ERNIE-5.5-Flash-Preview-BF16", trust_remote_code=True,
                dtype="bfloat16", tensor_parallel_size=1, pipeline_parallel_size=1,
                max_model_len=2048, quantization="experts_int8", gpu_memory_utilization=0.5)
cfg = ea.create_engine_config()

init_distributed_environment(world_size=1, rank=0, local_rank=0,
                             distributed_init_method="tcp://127.0.0.1:29512")

import vllm_ernie.models.ernie5_5.nvidia.attention as A
import vllm_ernie.models.ernie5_5.nvidia.model as M

with set_current_vllm_config(cfg):
    initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    print("M.Ernie5_5DSAAttention =", getattr(M, "Ernie5_5DSAAttention", None))
    cls = getattr(M, "Ernie5_5DSAAttention", None)
    if cls is not None:
        m = cls(cfg, prefix="model.layers.7.attn")
        print("\n== DSA 层（第 7 层）实际建出的参数")
        for n, p in m.named_parameters():
            print(f"  {n:52s} {tuple(p.shape)}")
