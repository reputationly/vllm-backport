"""WP3: 把 dummy 模型"实体化"成一个可加载的 W4A16 产物（ct 命名口径）。

模型以 **ct 量化配置**实例化 → MoE/Linear 的参数名与形状就是
`*.weight_packed / *.weight_scale / *.weight_zero_point` 等真实布局；
本脚本按这些名字/形状/类型填上合法取值并写成 safetensors，
用来验证"产物 → fork → Marlin → 出 token"这条链。
"""

import argparse
import json
import os
import shutil

import torch

SRC_ARTIFACT = "/tmp/w4a16"  # 已带 compressed-tensors quantization_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29581")

    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs

    ea = EngineArgs(
        model=SRC_ARTIFACT,
        load_format="dummy",
        hf_overrides=json.load(open("/tmp/tiny_mixed.json")),
        max_model_len=4096,
        block_size=256,
        enforce_eager=True,
        gpu_memory_utilization=0.30,
    )
    vllm_config = ea.create_engine_config()
    ctx = set_current_vllm_config(vllm_config)
    ctx.__enter__()  # 保持引用，避免被 GC 提前 __exit__

    import vllm.distributed.parallel_state as ps

    ps.init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method="env://"
    )
    ps.initialize_model_parallel(tensor_model_parallel_size=1)

    from vllm.model_executor.model_loader.utils import initialize_model

    model = initialize_model(vllm_config=vllm_config)

    torch.manual_seed(0)
    out = {}
    kinds = {"packed": 0, "scale": 0, "zp": 0, "other": 0}
    for name, p in model.named_parameters():
        if "weight_packed" in name:
            out[name] = torch.randint(0, 2**31 - 1, p.shape, dtype=torch.int32)
            kinds["packed"] += 1
        elif name.endswith("_scale") and p.dtype in (torch.float16, torch.bfloat16):
            out[name] = (torch.rand(p.shape, dtype=torch.float32) * 0.01 + 0.001).to(p.dtype)
            kinds["scale"] += 1
        elif "zero_point" in name:
            out[name] = torch.randint(0, 8, p.shape, dtype=p.dtype)
            kinds["zp"] += 1
        else:
            out[name] = (torch.randn(p.shape, dtype=torch.float32) * 0.02).to(p.dtype)
            kinds["other"] += 1
    print("materialized:", kinds, "total:", len(out))

    # --- 反向映射：vLLM 参数名 -> checkpoint 名，并用 mapper 验证往返 ---
    from vllm_ernie.models.ernie5_5.nvidia.model import ernie5_5_mapper as M

    inv = sorted(
        ((v, k) for k, v in M.orig_to_new_substr.items() if v),
        key=lambda kv: -len(kv[0]),
    )

    def to_hf(name: str) -> str:
        cand = name
        for vsub, hsub in inv:
            if vsub in cand:
                cand = cand.replace(vsub, hsub, 1)
                break
        return cand

    renamed, verified, failed = {}, 0, []
    for name, t in out.items():
        hf = to_hf(name)
        if M._map_name(hf) == name:
            verified += 1
        else:
            failed.append(name)
        # 自定义加载器会对 mapping_proj.weight 做转置，这里预转置
        if hf.endswith("mapping_proj.weight") and t.dim() == 2:
            t = t.t().contiguous()
        renamed[hf] = t
    print(f"rename: verified={verified} fallback={len(failed)}")
    for f in failed[:5]:
        print("   unmapped:", f, "->", to_hf(f))
    out = renamed

    os.makedirs(args.out, exist_ok=True)
    from safetensors.torch import save_file

    shard = "model-00001-of-00001.safetensors"
    save_file({k: v.contiguous() for k, v in out.items()}, os.path.join(args.out, shard), metadata={"format": "pt"})
    json.dump({"metadata": {}, "weight_map": {k: shard for k in out}},
              open(os.path.join(args.out, "model.safetensors.index.json"), "w"))
    # config.json 必须是"真实 config + tiny 覆盖"（否则按 280B 分配 → OOM）
    cfg = json.load(open(os.path.join(SRC_ARTIFACT, "config.json")))
    cfg.update(json.load(open("/tmp/tiny_mixed.json")))
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    for f in ("quantize_config.json", "tokenizer.json", "tokenizer_config.json",
              "generation_config.json"):
        s = os.path.join(SRC_ARTIFACT, f)
        if os.path.exists(s):
            shutil.copy(s, os.path.join(args.out, f))
    size = sum(t.numel() * t.element_size() for t in out.values())
    print(f"wrote {len(out)} tensors {size/2**20:.1f} MiB -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
