"""WP3: 生成一个**能被真加载**的 tiny W4A16 产物（vLLM 参数名口径）。

思路：直接用 dummy 模型的 `named_parameters()`（形状/名字都与引擎期望一致），
把 2D 的 expert 打包张量按 (E*rows, K) 摊平后做 group-64 非对称量化，
其余张量随机 bf16；权重以 **vLLM 参数名** 写入 safetensors（插件的
WeightsMapper 对已是 vLLM 风格的名字不做替换，可原样命中）。
"""

import argparse
import json
import os
import re

import torch

TINY_CFG = "/tmp/tiny_mixed.json"
GROUP = 64
EXPERT_RE = re.compile(r"experts\.(w13_weight|w2_weight)$")


def quantize_asym_flat(w2d: torch.Tensor):
    n, k = w2d.shape
    v = w2d.view(n, k // GROUP, GROUP).float()
    mn, mx = v.amin(-1), v.amax(-1)
    step = ((mx - mn) / 15).clamp_min(1e-12)
    zp = (-mn / step).round().clamp(0, 15)
    q = ((v / step.unsqueeze(-1)) + zp.unsqueeze(-1)).round().clamp(0, 15).to(torch.int8)
    return q.reshape(n, k), step.to(torch.float16), zp.to(torch.int8)


def pack_qweight(q):
    n, k = q.shape
    v = q.to(torch.int32).view(n, k // 8, 8) << torch.arange(0, 32, 4, device=q.device, dtype=torch.int32)
    return v.sum(-1).to(torch.int32).t().contiguous()


def pack_qzeros(zp):
    n, kg = zp.shape
    v = zp.t().contiguous().to(torch.int32).view(kg, n // 8, 8) << torch.arange(0, 32, 4, device=zp.device, dtype=torch.int32)
    return v.sum(-1).to(torch.int32).contiguous()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29571")

    from vllm.engine.arg_utils import EngineArgs
    from vllm.config import set_current_vllm_config

    ea = EngineArgs(
        model="/root/Models/ERNIE-5.5-Flash-Base-BF16",
        load_format="dummy",
        hf_overrides=json.load(open(TINY_CFG)),
        max_model_len=4096,
        block_size=256,
        enforce_eager=True,
        gpu_memory_utilization=0.30,
    )
    vllm_config = ea.create_engine_config()
    ctx = set_current_vllm_config(vllm_config)
    ctx.__enter__()

    import vllm.distributed.parallel_state as ps

    ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
    ps.initialize_model_parallel(tensor_model_parallel_size=1)

    from vllm.model_executor.model_loader.utils import initialize_model

    model = initialize_model(vllm_config=vllm_config)

    torch.manual_seed(0)
    out, n_q = {}, 0
    for name, p in model.named_parameters():
        w = p.detach().to("cpu")
        if w.dim() >= 2 and EXPERT_RE.search(name):
            flat = w.reshape(-1, w.shape[-1]).float()
            src = (torch.randn_like(flat) * 0.02).to(torch.bfloat16).float()
            q, scale, zp = quantize_asym_flat(src)
            stem = name[: -len(".weight")] if name.endswith(".weight") else name
            out[stem + ".qweight"] = pack_qweight(q)
            out[stem + ".qzeros"] = pack_qzeros(zp)
            out[stem + ".scales"] = scale.contiguous()
            n_q += 1
        elif (
            w.dim() >= 2
            and w.shape[-1] % GROUP == 0
            and (w.reshape(-1, w.shape[-1]).shape[0] % 8 == 0)
            and re.search(r"experts\.|shared_experts\.", name)
        ):
            # 其余 2D 权重也量化，覆盖 Linear 的 Marlin 路径
            flat = w.reshape(-1, w.shape[-1]).float()
            src = (torch.randn_like(flat) * 0.02).to(torch.bfloat16).float()
            q, scale, zp = quantize_asym_flat(src)
            stem = name[: -len(".weight")] if name.endswith(".weight") else name
            out[stem + ".qweight"] = pack_qweight(q)
            out[stem + ".qzeros"] = pack_qzeros(zp)
            out[stem + ".scales"] = scale.contiguous()
            n_q += 1
        else:
            out[name] = (torch.randn_like(w.float()) * 0.02).to(w.dtype)

    os.makedirs(args.out, exist_ok=True)
    from safetensors.torch import save_file

    shard = "model-00001-of-00001.safetensors"
    save_file(out, os.path.join(args.out, shard), metadata={"format": "pt"})
    json.dump({"metadata": {}, "weight_map": {k: shard for k in out}},
              open(os.path.join(args.out, "model.safetensors.index.json"), "w"))

    cfg = json.load(open(os.path.join("/root/Models/ERNIE-5.5-Flash-Base-BF16", "config.json")))
    cfg.update(json.load(open(TINY_CFG)))
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {"group_0": {"targets": ["Linear"],
            "weights": {"num_bits": 4, "type": "int", "strategy": "group",
                        "group_size": GROUP, "symmetric": False}}},
    }
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    json.dump({"bits": 4, "group_size": GROUP, "sym": False},
              open(os.path.join(args.out, "quantize_config.json"), "w"))
    import shutil

    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        s = os.path.join("/root/Models/ERNIE-5.5-Flash-Base-BF16", f)
        if os.path.exists(s):
            shutil.copy(s, os.path.join(args.out, f))

    size = sum(t.numel() * t.element_size() for t in out.values())
    print(f"wrote {len(out)} tensors ({n_q} quantized) {size/2**20:.1f} MiB -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
