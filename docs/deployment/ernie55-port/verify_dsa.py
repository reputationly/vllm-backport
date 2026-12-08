"""逐张量判定 DSA 层（第 7 层）在 A100 部署下的加载结局：正常 / 静默截断 / 无家可归(未初始化)。"""
import json, os, struct
os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29513")
import vllm.plugins as P; P.load_general_plugins()
from vllm.engine.arg_utils import EngineArgs
from vllm.config.vllm import set_current_vllm_config
from vllm.distributed.parallel_state import init_distributed_environment, initialize_model_parallel

MODEL = "/root/Models/ERNIE-5.5-Flash-Preview-BF16"
"""mapper 表（来自插件 model.py:606-615 + patch_mapper 补的两条）"""
MAP = [
    (".self_attn.core_attention.softmax_offset", ".attn.attn_sink"),
    (".self_attn.core_attention.", ".attn."),
    (".self_attn.gate_proj.", ".attn.o_gate."),
    (".self_attn.vha_postmix_", ".attn.vha."),
    (".self_attn.q_layernorm.", ".attn.q_norm."),
    (".self_attn.kv_layernorm.", ".attn.kv_norm."),
    (".self_attn.q_a_layernorm.", ".attn.q_norm."),
    (".self_attn.kv_a_layernorm.", ".attn.kv_norm."),
    (".self_attn.linear_q_up_proj.", ".attn.wq_b."),
    (".self_attn.linear_o_group_proj.", ".attn.wo_a"),
    (".self_attn.o_proj.", ".attn.wo_b."),
    (".self_attn.", ".attn."),
]
def mname(k):
    for a, b in MAP:
        if a in k:
            return k.replace(a, b)
    return k

idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
headers = {}
for f in sorted({idx[k] for k in idx if ".layers.7." in k}):
    with open(os.path.join(MODEL, f), "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8)); headers.update(json.loads(fh.read(n)))

ea = EngineArgs(model=MODEL, trust_remote_code=True, dtype="bfloat16",
                tensor_parallel_size=1, pipeline_parallel_size=1,
                max_model_len=2048, quantization="experts_int8", gpu_memory_utilization=0.5)
cfg = ea.create_engine_config()
init_distributed_environment(world_size=1, rank=0, local_rank=0,
                             distributed_init_method="tcp://127.0.0.1:29513")
import vllm_ernie.models.ernie5_5.nvidia.model as M
with set_current_vllm_config(cfg):
    initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    mod = M.Ernie5_5DSAAttention(cfg, prefix="model.layers.7.attn")
params = {n: tuple(p.shape) for n, p in mod.named_parameters()}
print("模型参数:", len(params))

used = set(); rows = []
for k in sorted(x for x in idx if ".layers.7." in x and "self_attn" in x):
    ck_shape = headers.get(k, {}).get("shape")
    tgt = mname(k).split("layers.7.")[1]
    short = tgt[len("attn."):] if tgt.startswith("attn.") else tgt
    hit = short if short in params else None
    if hit is None:
        rows.append(("NOT_LOADED", k.split("self_attn.")[1], ck_shape, tgt)); continue
    used.add(hit)
    pshape = params[hit]
    if ck_shape == list(pshape) or ck_shape == pshape:
        rows.append(("OK", k.split("self_attn.")[1], ck_shape, hit))
    else:
        rows.append(("TRUNCATED", k.split("self_attn.")[1], ck_shape, f"{hit}{pshape}"))

for r in rows:
    print(f"  {r[0]:11s} {r[1]:46s} ck={r[2]} -> {r[3]}")
print("\n== 没有任何 checkpoint 张量喂给它的模型参数（=未初始化）")
for p in params:
    if p not in used:
        print(f"  UNINIT {p:46s} {params[p]}")
