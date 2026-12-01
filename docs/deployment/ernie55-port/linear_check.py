"""Compare a Marlin quantized Linear (shared_experts.gate_up_proj) against torch dequant."""

import json
import os
import sys

import torch
from safetensors import safe_open

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29671")
GROUP = 64


def dequant_ours(art, prefix):
    """Rebuild the fp weight from our packed tensors (matching wp3_fused layout)."""
    idx = json.load(open(f"{art}/model.safetensors.index.json"))["weight_map"]
    out = {}
    for suffix in ("weight_packed", "weight_scale"):
        k = f"{prefix}.{suffix}"
        with safe_open(f"{art}/{idx[k]}", framework="pt") as f:
            out[suffix] = f.get_tensor(k)
    qw = out["weight_packed"].to(torch.int32)      # [N, K/8]
    sc = out["weight_scale"].float()              # [N, K/g]
    n = qw.shape[0]
    k8 = qw.shape[1]
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=qw.device)
    v = (qw.unsqueeze(-1) >> shifts) & 0xF         # [N, K/8, 8]
    q = v.reshape(n, k8 * 8).float()
    return (q - 8.0) * sc.repeat_interleave(GROUP, dim=1)


def main() -> int:
    art = sys.argv[1]
    from vllm.config import VllmConfig, set_current_vllm_config

    c0 = set_current_vllm_config(VllmConfig())
    c0.__enter__()
    import vllm.distributed.parallel_state as ps

    ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
    ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    from vllm.engine.arg_utils import EngineArgs

    ea = EngineArgs(model=art, load_format="auto", max_model_len=512, block_size=256,
                    enforce_eager=True, gpu_memory_utilization=0.45)
    vc = ea.create_engine_config()
    ctx = set_current_vllm_config(vc)
    ctx.__enter__()
    from vllm.model_executor.model_loader import get_model_loader

    m = get_model_loader(vc.load_config).load_model(vllm_config=vc, model_config=vc.model_config)

    lin = m.model.layers[1].ffn.shared_experts.gate_up_proj
    x = torch.randn(4, 2048, device="cuda", dtype=torch.bfloat16) * 0.05
    with torch.no_grad():
        got = lin(x).float().cpu()

    ref_w = dequant_ours(art, "model.layers.1.block_sparse_moe.shared_experts.gate_up_proj")
    ref = (x.float().cpu() @ ref_w.t())

    d = (got - ref).abs()
    print(f"got{tuple(got.shape)} ref{tuple(ref.shape)}")
    print(f"max_abs={d.max().item():.4e} mean_abs={d.mean().item():.4e} "
          f"ref_absmean={ref.abs().mean().item():.4e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
