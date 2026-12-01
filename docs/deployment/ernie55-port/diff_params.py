"""Full diff: model parameters vs artifact tensors (4-layer dummy model)."""

import json
import os
import re
import sys

TINY = "/tmp/tiny_mixed.json"


def main() -> int:
    art = sys.argv[1] if len(sys.argv) > 1 else "/w4a16/r5"
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29601")

    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs

    ea = EngineArgs(
        model=art, load_format="dummy", hf_overrides=json.load(open(TINY)),
        max_model_len=1024, block_size=256, enforce_eager=True, gpu_memory_utilization=0.30,
    )
    vc = ea.create_engine_config()
    ctx = set_current_vllm_config(vc)
    ctx.__enter__()

    import vllm.distributed.parallel_state as ps

    ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
    ps.initialize_model_parallel(tensor_model_parallel_size=1)

    from vllm.model_executor.model_loader.utils import initialize_model

    model = initialize_model(vllm_config=vc)
    params = {n for n, _ in list(model.named_parameters()) + list(model.named_buffers())}
    # 归一化层号
    def norm(n):
        return re.sub(r"layers\.\d+\.", "layers.N.", n)

    params_n = {norm(p) for p in params}

    from vllm_ernie.models.ernie5_5.nvidia.model import ernie5_5_mapper as M

    idx = json.load(open(os.path.join(art, "model.safetensors.index.json")))["weight_map"]
    art_n = {}
    for k in idx:
        mapped = M._map_name(k) or k
        art_n[norm(mapped)] = k

    missing = sorted(p for p in params_n if p not in art_n)
    extra = sorted(a for a in art_n if a not in params_n)
    print(f"model params: {len(params_n)}, artifact names: {len(art_n)}")
    shape_of = {norm(n): tuple(t.shape) for n, t in list(model.named_parameters()) + list(model.named_buffers())}
    print(f"MISSING (model needs, artifact lacks): {len(missing)}")
    for m in missing[:15]:
        print("   -", m, shape_of.get(m))
    print(f"EXTRA (artifact has, model lacks): {len(extra)}")
    for e in extra[:15]:
        print("   +", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
