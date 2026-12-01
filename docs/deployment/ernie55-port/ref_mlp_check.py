"""WP2a: dense SiTU-GLU MLP (merged gate_up packing) vs torch reference.

用 layer 0 的**真实权重**验证插件 `Ernie5_5MLP`：
  gate_up_proj 槽位 0 = w1/gate_proj，槽位 1 = w3/up_proj（静态度量最易错处）；
  out = down_proj( SiTU(gate) * linear_beta*tanh(up/linear_beta) )。
"""

import os

import torch
from safetensors import safe_open

import vllm.distributed as vd

vd.get_tensor_model_parallel_world_size = lambda: 1
vd.get_tensor_model_parallel_rank = lambda: 0

ROOT = "/root/Models/ERNIE-5.5-Flash-Base-BF16"
P = "model.layers.0.mlp."
BETA = 4.0
LINEAR_BETA = 25.0


def fetch(key: str) -> torch.Tensor:
    import json

    idx = json.load(open(os.path.join(ROOT, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(ROOT, idx[key]), framework="pt") as f:
        return f.get_tensor(key)


def ref_mlp(x: torch.Tensor, gate_w, up_w, down_w) -> torch.Tensor:
    gate_w, up_w, down_w = (w.float().cuda() for w in (gate_w, up_w, down_w))
    g = x.float() @ gate_w.float().t()
    u = x.float() @ up_w.float().t()
    gate_out = (0.5 * BETA) * torch.tanh(g / BETA) * (1.0 + torch.tanh(g * 0.5))
    up_out = LINEAR_BETA * torch.tanh(u / LINEAR_BETA)
    return (gate_out * up_out) @ down_w.float().t()


def _init_tp():
    import os as _os

    import vllm.distributed.parallel_state as ps

    _os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    _os.environ.setdefault("MASTER_PORT", "29555")
    ps.init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method="env://"
    )
    ps.initialize_model_parallel(tensor_model_parallel_size=1)
    print("tp group: world_size=", ps.get_tensor_model_parallel_world_size())


def main() -> int:
    from vllm.config import VllmConfig, set_current_vllm_config

    ctx = set_current_vllm_config(VllmConfig())
    ctx.__enter__()
    _init_tp()
    from vllm_ernie.models.ernie5_5.config import Ernie5_5Config
    from vllm_ernie.models.ernie5_5.nvidia.moe import Ernie5_5MLP

    cfg = Ernie5_5Config.from_pretrained(ROOT)
    torch.set_default_dtype(torch.bfloat16)
    mlp = Ernie5_5MLP(cfg, cfg.intermediate_size, quant_config=None).cuda().eval()

    gate_w = fetch(P + "gate_proj.weight")  # [I, H]
    up_w = fetch(P + "up_proj.weight")  # [I, H]
    down_w = fetch(P + "down_proj.weight")  # [H, I]
    print("weights:", tuple(gate_w.shape), tuple(up_w.shape), tuple(down_w.shape))

    mlp.gate_up_proj.weight.data.copy_(torch.cat([gate_w, up_w], dim=0).to(mlp.gate_up_proj.weight.dtype))
    mlp.down_proj.weight.data.copy_(down_w.to(mlp.down_proj.weight.dtype))

    torch.manual_seed(0)
    x = (torch.randn(16, cfg.hidden_size, device="cuda") * 0.05).to(torch.bfloat16)
    with torch.no_grad():
        got = mlp(x).float()
    want = ref_mlp(x, gate_w, up_w, down_w)
    d = (got - want).abs().max().item()
    rel = d / want.abs().max().clamp_min(1e-6).item()
    print(f"MLP: max_abs={d:.3e} max_rel={rel:.3e}")
    ok = rel < 1e-2
    print(f"WORST_REL={rel:.3e} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
