import json, os, sys
os.environ.setdefault("MASTER_ADDR","127.0.0.1"); os.environ.setdefault("MASTER_PORT","29721")
from vllm.config import VllmConfig, set_current_vllm_config
c0=set_current_vllm_config(VllmConfig()); c0.__enter__()
import vllm.distributed.parallel_state as ps
ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
from vllm.engine.arg_utils import EngineArgs
N = int(sys.argv[1])
ea=EngineArgs(model="/models/Models/ERNIE-5.5-Flash-Base-BF16", load_format="dummy",
              hf_overrides={"num_hidden_layers": N},
              max_model_len=256, block_size=256, enforce_eager=True, gpu_memory_utilization=0.35)
vc=ea.create_engine_config(); ctx=set_current_vllm_config(vc); ctx.__enter__()
from vllm.model_executor.model_loader.utils import initialize_model
m=initialize_model(vllm_config=vc)
names=[n for n,_ in m.named_parameters() if n.startswith("model.layers.7.attn.") and "norm" in n]
print(f"N={N} layer7 norms:", names)
cfg=vc.model_config.hf_config
print(f"N={N} is_dsa(7):", cfg.is_dsa_layer(7))
