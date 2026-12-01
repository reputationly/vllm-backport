"""分析官方 Preview-FP8 checkpoint：哪些层没被量化（=敏感层保留）。"""
import json, re
from collections import Counter

IDX = "/root/Models/ERNIE-5.5-Flash-Preview-FP8/model.safetensors.index.json"
wm = json.load(open(IDX))["weight_map"]
keys = list(wm)
print(f"总张量数: {len(keys)}")

has_scale = {k for k in keys if k.endswith("weight_scale_inv") or k.endswith("weight_scale")}
base = {k for k in keys if not re.search(r"(weight_scale_inv|weight_scale|input_scale)$", k)}
print(f"scale 张量: {len(has_scale)}  |  非 scale 张量: {len(base)}")

# 哪些“可量化权重”没有配套 scale
def stem(k):
    return re.sub(r"\.(weight|bias)$", "", k)
quant_stems = {stem(k) for k in has_scale}
unquant = sorted(k for k in base if k.endswith(".weight") and stem(k) not in quant_stems)
print(f"\n没有配套 scale 的 .weight 张量: {len(unquant)}")

# 按模块类别聚合
def kind(k):
    for pat, name in [
        (r"embed_tokens|embedding", "embedding"),
        (r"lm_head|output", "lm_head/output"),
        (r"layernorm|_norm|norm\.|q_norm|kv_norm|q_a_layernorm", "norm"),
        (r"\.mlp\.gate|router|gate\.weight|e_score", "moe_gate/router"),
        (r"experts\.", "routed_experts"),
        (r"shared_expert", "shared_expert"),
        (r"indexer", "dsa_indexer"),
        (r"attn\.", "attention"),
        (r"hc_|mhc", "mHC"),
        (r"mtp|dspark", "dspark/mtp"),
    ]:
        if re.search(pat, k, re.I):
            return name
    return "other"
c = Counter(kind(k) for k in sorted(set(unquant)))
print("未量化 .weight 的类别分布:")
for k, v in c.most_common():
    print(f"  {k:16s} {v}")

print("\n各示例（每类取 2 个）:")
seen = {}
for k in unquant:
    kk = kind(k)
    if len(seen.get(kk, [])) < 2:
        seen.setdefault(kk, []).append(k)
for kk, v in seen.items():
    print(f"  [{kk}]")
    for x in v:
        print(f"      {x}")

# 已量化的：专家/注意力的 scale 粒度
sm = [k for k in has_scale if "experts" in k][:3]
print("\n专家 scale 示例:", sm)
print("专家是否 MN-major(scale 数=2*N):", sm[0] if sm else "-")
