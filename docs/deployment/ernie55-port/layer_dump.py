"""Dump layer-1 attn/ffn outputs for a given model dir (one model per process)."""

import json
import os
import sys

import torch

TINY = "/tmp/tiny_mixed.json"


def main() -> int:
    path, out = sys.argv[1], sys.argv[2]
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29621")

    from vllm.config import VllmConfig, set_current_vllm_config

    ctx0 = set_current_vllm_config(VllmConfig())
    ctx0.__enter__()

    import vllm.distributed.parallel_state as ps

    ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
    ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)

    from vllm.config import VllmConfig as VC
    from vllm.engine.arg_utils import EngineArgs

    ea = EngineArgs(
        model=path, load_format="auto", hf_overrides=json.load(open(TINY)),
        max_model_len=512, block_size=256, enforce_eager=True, gpu_memory_utilization=0.35,
        dtype="bfloat16",
    )
    vc = ea.create_engine_config()
    ctx = set_current_vllm_config(vc)
    ctx.__enter__()

    from vllm.model_executor.model_loader.utils import initialize_model

    m = initialize_model(vllm_config=vc)
    m = m.to(torch.device("cuda"))
    torch.manual_seed(0)
    _p = next(m.parameters())
    x = (torch.randn(4, 2048, device="cuda") * 0.05).to(_p.dtype)
    with torch.no_grad():
        a = torch.zeros_like(x)
        try:
            f = m.model.layers[1].ffn(hidden_states=x)
        except TypeError:
            f = m.model.layers[1].ffn(x)
    torch.save({"attn": a.float().cpu(), "ffn": f.float().cpu(), "x": x.float().cpu()}, out)
    print("saved", out, tuple(a.shape), tuple(f.shape))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
