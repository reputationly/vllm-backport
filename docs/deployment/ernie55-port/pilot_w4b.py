"""W4 单层试点：只量化 routed experts（shared 保持 BF16），产出 2 层可加载产物。

用法：python3 pilot_w4.py --src <Preview-BF16> --out <dir> --layers 2 --quant-layer 1 [--sym]
"""
import argparse, json, os, re, resource, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP = 64

def pack_rows(q: torch.Tensor) -> torch.Tensor:
    """q [N,K] int8 -> [K/8, N] int32（低位在前）"""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    n, k = q.shape
    v = q.to(torch.int32).view(n, k // 8, 8) << shifts
    return v.sum(-1).to(torch.int32).t().contiguous()

def pack_zp(zp: torch.Tensor) -> torch.Tensor:
    """zp [N,K/g] -> [K/g, N/8] int32"""
    n, kg = zp.shape
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    v = zp.t().contiguous().to(torch.int32).view(kg, n // 8, 8) << shifts
    return v.sum(-1).to(torch.int32).contiguous()

def quant(w: torch.Tensor, sym=False):
    n, k = w.shape
    v = w.view(n, k // GROUP, GROUP).float()
    if sym:
        amax = v.abs().amax(-1).clamp_min(1e-12)
        step = amax / 7.0
        zp = torch.full_like(step, 8)
    else:
        mn, mx = v.amin(-1), v.amax(-1)
        step = ((mx - mn) / 15).clamp_min(1e-12)
        zp = (-mn / step).round().clamp(0, 15)
    q = ((v / step.unsqueeze(-1)) + zp.unsqueeze(-1)).round().clamp(0, 15).to(torch.int8)
    return q.reshape(n, k), step.to(torch.float16), zp.to(torch.int8)

def dequant(q, step, zp):
    """反量化（用于 L1 误差自检）"""
    n, k = q.shape
    v = (q.view(n, k // GROUP, GROUP).float() - zp.float().unsqueeze(-1)) * step.float().unsqueeze(-1)
    return v.reshape(n, k)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--quant-layer", type=int, default=1)
    ap.add_argument("--sym", action="store_true")
    a = ap.parse_args()

    idx = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))["weight_map"]
    os.makedirs(a.out, exist_ok=True)
    new_map, total = {}, 0
    rel_err = []

    def fetch(key):
        with safe_open(os.path.join(a.src, idx[key]), framework="pt") as f:
            return f.get_tensor(key)

    def emit(d, i, n):
        fn = f"model-{i:05d}-of-{n:05d}.safetensors"
        save_file(d, os.path.join(a.out, fn), metadata={"format": "pt"})
        for k in d:
            new_map[k] = fn

    d = {}
    for key in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
        if key in idx:
            d[key] = fetch(key).contiguous()
    emit(d, 0, a.layers + 1); total += sum(t.numel() * t.element_size() for t in d.values()); del d

    for layer in range(a.layers):
        d = {}
        pref = f"model.layers.{layer}."
        keys = [k for k in idx if k.startswith(pref)]
        experts = sorted({int(m.group(1)) for k in keys if (m := re.search(r"experts\.(\d+)\.", k))})
        do_quant = (layer == a.quant_layer and bool(experts))
        keep_skipped = set()
        quant_shared = os.environ.get("QUANT_SHARED") == "1"
        for key in keys:
            if re.search(r"(?<!shared_)experts\.\d+\.w[123]\.weight$", key):
                continue
            if quant_shared and re.search(r"shared_experts\.w[123]\.weight$", key):
                continue
            d[key] = fetch(key).contiguous()
        if experts:
            w1 = torch.stack([fetch(f"{pref}block_sparse_moe.experts.{e}.w1.weight") for e in experts])
            w3 = torch.stack([fetch(f"{pref}block_sparse_moe.experts.{e}.w3.weight") for e in experts])
            w2 = torch.stack([fetch(f"{pref}block_sparse_moe.experts.{e}.w2.weight") for e in experts])
            w13 = torch.cat([w1, w3], dim=1)  # [E,2I,H]
            if do_quant:
                for name, w in (("w13", w13), ("w2", w2)):
                    qs, ss, zs = [], [], []
                    for ei in range(w.shape[0]):
                        q, s, z = quant(w[ei], sym=a.sym)
                        dq = dequant(q, s, z)
                        rel_err.append(((dq - w[ei]).norm() / w[ei].norm()).item())
                        qs.append(pack_rows(q).t())
                        ss.append(s)
                        zs.append(pack_zp(z))
                    qw = torch.stack(qs).transpose(1, 2).contiguous()   # [E,K/8,N]
                    sc = torch.stack(ss).transpose(1, 2).contiguous()   # [E,N,K/g]
                    zp = torch.stack(zs).contiguous()                   # [E,K/g,N/8]
                    base = f"{pref}block_sparse_moe.experts.routed_experts.{name}"
                    d[base + "_weight_packed"] = qw
                    d[base + "_weight_scale"] = sc
                    d[base + "_weight_zero_point"] = zp
                    d[base + "_weight_shape"] = torch.tensor([[w.shape[1], w.shape[2]]] * w.shape[0], dtype=torch.int64)
                print(f"layer {layer}: quantized {len(experts)} experts；mean rel_err={sum(rel_err)/len(rel_err)*100:.2f}%", flush=True)
            else:
                # 未量化层：按融合布局写回 BF16
                for name, w in (("w13", w13), ("w2", w2)):
                    base = f"{pref}block_sparse_moe.experts.routed_experts.{name}"
                    d[base + "_weight"] = w.contiguous()
        if do_quant and quant_shared:
            sh = {n: [k for k in keys if k.endswith(f"shared_experts.{n}.weight")] for n in ("w1","w3","w2")}
            if sh["w1"] and sh["w3"] and sh["w2"]:
                gu = torch.cat([fetch(sh["w1"][0]), fetch(sh["w3"][0])], dim=0)
                dn = fetch(sh["w2"][0])
                for tag, w in (("gate_up_proj", gu), ("down_proj", dn)):
                    q, sc, zp = quant(w, sym=a.sym)
                    base = f"{pref}block_sparse_moe.shared_experts.{tag}"
                    d[base + ".weight_packed"] = pack_rows(q).t().contiguous()
                    d[base + ".weight_scale"] = sc.contiguous()
                    d[base + ".weight_zero_point"] = pack_zp(zp).t().contiguous() if zp.shape[1] % 8 == 0 else pack_zp(zp)
                    d[base + ".weight_shape"] = torch.tensor(list(w.shape), dtype=torch.int64)
                print(f"layer {layer}: shared_experts quantized too", flush=True)
        emit(d, layer + 1, a.layers + 1)
        total += sum(x.numel() * x.element_size() for x in d.values())
        print(f"layer {layer}: {len(d)} tensors, peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MiB", flush=True)
        del d

    json.dump({"metadata": {"total_size": total}, "weight_map": new_map},
              open(os.path.join(a.out, "model.safetensors.index.json"), "w"))
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    cfg["num_hidden_layers"] = a.layers
    cfg.pop("quantization_config", None)
    if rel_err:
        cfg["quantization_config"] = {
            "quant_method": "compressed-tensors", "format": "pack-quantized",
            "config_groups": {"group_0": {"targets": ["re:.*routed_experts.*"],
                "weights": {"num_bits": 4, "type": "int", "strategy": "group",
                            "group_size": GROUP, "symmetric": bool(a.sym)}}}}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        p = os.path.join(a.src, f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(a.out, f))
    if rel_err:
        print(f"L1 权重误差: mean={sum(rel_err)/len(rel_err)*100:.2f}%  max={max(rel_err)*100:.2f}%  (n={len(rel_err)})")
    print(f"done: {len(new_map)} tensors {total/2**20:.0f} MiB", flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
