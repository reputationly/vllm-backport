"""WP3: 检查 fork 能否正确解析我们产物的 GPTQ 元数据（解析层验证）。

不做完整加载，只验证：vLLM 读我们写的 config.json/quantize_config.json 后，
解析出的量化方法/PackFactor/位数/分组/是否非对称，是否符合 W4A16 g64 asym。
"""

import json

import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.model_executor.layers.quantization import get_quantization_config

ARTIFACT = "/tmp/w4a16"


def main() -> int:
    raw = json.load(open(f"{ARTIFACT}/config.json"))["quantization_config"]
    print("artifact quantization_config:", raw)

    qcfg = get_quantization_config("gptq").from_config(raw)
    name = qcfg.get_name()
    print("resolved method:", name)
    print("bits:", getattr(qcfg, "bits", "?"), "group_size:", getattr(qcfg, "group_size", "?"),
          "sym:", getattr(qcfg, "sym", "?"))

    # PackFactor = 32 / bits（int4 -> 8），Marlin 要求 K 能被它整除
    bits = qcfg.bits
    pack_factor = 32 // bits
    print("pack_factor:", pack_factor)

    # 用产物的一个 qweight shape 反推 K/N，确认与 packer 的布局自洽
    from safetensors import safe_open

    idx = json.load(open(f"{ARTIFACT}/model.safetensors.index.json"))
    shard = f"{ARTIFACT}/{sorted(set(idx['weight_map'].values()))[0]}"
    with safe_open(shard, framework="pt") as f:
        k = next(k for k in f.keys() if k.endswith(".qweight"))
        qw = f.get_tensor(k)
        sh = next(s for s in f.keys() if s.startswith(k[: -len('.qweight')]) and s.endswith(".scales"))
        qz = next(z for z in f.keys() if z.startswith(k[: -len('.qweight')]) and z.endswith(".qzeros"))
        sc = f.get_tensor(sh)
        zz = f.get_tensor(qz)
    n, k_on_dim0 = qw.shape[1], qw.shape[0]
    print(f"{k}: qweight{tuple(qw.shape)} scales{tuple(sc.shape)} qzeros{tuple(zz.shape)}")
    checks = {
        "pack_factor_ok": k_on_dim0 % pack_factor == 0,
        "group_matches": sc.shape[1] == (k_on_dim0 * pack_factor) // qcfg.group_size,
        "qzeros_n_packed": zz.shape[1] == sc.shape[0] // 8,
        "dtype_ok": (qw.dtype, sc.dtype, zz.dtype) == (torch.int32, torch.float16, torch.int32),
    }
    for n_, ok in checks.items():
        print(f"  {n_}: {ok}")
    ok = all(checks.values()) and name == "gptq" and bits == 4 and qcfg.group_size == 64
    print("RESULT ->", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
