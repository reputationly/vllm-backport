"""全量 W4 构建（多进程版）：按层并行量化，直接写 NFS。

用法（在 m 上的容器里）：
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 build_full_w4_mp.py <src> <out> [workers]
"""
import json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC, OUT = sys.argv[1], sys.argv[2]
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 16
G = 64

FLIP = os.environ.get("NIBBLE_FLIP") == "1"

def pack_rows(q):
    shifts = (torch.arange(28, -1, -4, dtype=torch.int32) if FLIP
              else torch.arange(0, 32, 4, dtype=torch.int32))
    n, k = q.shape
    return ((q.to(torch.int32).view(n, k // 8, 8) << shifts).sum(-1).to(torch.int32)).t().contiguous()

def pack_zp(zp):
    shifts = (torch.arange(28, -1, -4, dtype=torch.int32) if FLIP
              else torch.arange(0, 32, 4, dtype=torch.int32))
    n, kg = zp.shape
    return ((zp.t().contiguous().to(torch.int32).view(kg, n // 8, 8) << shifts).sum(-1).to(torch.int32)).contiguous()

def quant(w):
    n, k = w.shape
    v = w.view(n, k // G, G).float()
    mn, mx = v.amin(-1), v.amax(-1)
    step = ((mx - mn) / 15).clamp_min(1e-12)
    zp = (-mn / step).round().clamp(0, 15)
    q = ((v / step.unsqueeze(-1)) + zp.unsqueeze(-1)).round().clamp(0, 15).to(torch.int8)
    return q.reshape(n, k), step.to(torch.float16), zp.to(torch.int8)

def process_layer(args):
    """返回 (layer, {name: tensor}, bytes)"""
    layer, idx_pairs, src, outdir, is_mtp = args
    idx = dict(idx_pairs)
    def fetch(k):
        with safe_open(os.path.join(src, idx[k]), framework="pt") as f:
            return f.get_tensor(k)
    pref = (f"model.mtp.{layer}." if is_mtp else f"model.layers.{layer}.")
    keys = [k for k in idx if k.startswith(pref)]
    out, ninfo = {}, {}
    experts = sorted({int(x.group(1)) for k in keys if (x := re.search(r"experts\.(\d+)\.", k))})
    for k in keys:
        if re.search(r"(?<!shared_)experts\.\d+\.w[123]\.weight$", k):
            continue
        if re.search(r"shared_experts\.w[123]\.weight$", k):
            continue
        out[k] = fetch(k).contiguous()
    if experts:
        CH = 32          # 每次只处理 32 个专家，控制内存
        for name, get_fn in (("w13", None), ("w2", None)):
            qs, ss, zs = [], [], []
            for c0 in range(0, len(experts), CH):
                chunk = experts[c0:c0 + CH]
                for e in chunk:
                    if name == "w13":
                        w = torch.cat([fetch(f"{pref}block_sparse_moe.experts.{e}.w1.weight"),
                                       fetch(f"{pref}block_sparse_moe.experts.{e}.w3.weight")], dim=0)
                    else:
                        w = fetch(f"{pref}block_sparse_moe.experts.{e}.w2.weight")
                    q, s, z = quant(w)
                    qs.append(pack_rows(q).t()); ss.append(s); zs.append(pack_zp(z))
                    del w, q
            base = f"{pref}block_sparse_moe.experts.routed_experts.{name}"
            out[base + "_weight_packed"] = torch.stack(qs).transpose(1, 2).contiguous()
            out[base + "_weight_scale"] = torch.stack(ss).transpose(1, 2).contiguous()
            out[base + "_weight_zero_point"] = torch.stack(zs).contiguous()
            n_, k_ = (out[base + "_weight_packed"].shape[2], out[base + "_weight_packed"].shape[1] * 8)
            out[base + "_weight_shape"] = torch.tensor([[n_, k_]] * len(experts), dtype=torch.int64)
            del qs, ss, zs
        sh = {n: [k for k in keys if k.endswith(f"shared_experts.{n}.weight")] for n in ("w1", "w3", "w2")}
        if sh["w1"] and sh["w3"] and sh["w2"]:
            gu = torch.cat([fetch(sh["w1"][0]), fetch(sh["w3"][0])], dim=0)
            dn = fetch(sh["w2"][0])
            for tag, w in (("gate_up_proj", gu), ("down_proj", dn)):
                q, sc, zp = quant(w)
                base = f"{pref}block_sparse_moe.shared_experts.{tag}"
                out[base + ".weight_packed"] = pack_rows(q).t().contiguous()
                out[base + ".weight_scale"] = sc.contiguous()
                out[base + ".weight_zero_point"] = pack_zp(zp).t().contiguous()
                out[base + ".weight_shape"] = torch.tensor(list(w.shape), dtype=torch.int64)
    fn = os.path.join(outdir, f"{'mtp' if is_mtp else 'layer'}-{layer:03d}.safetensors")
    save_file(out, fn, metadata={"format": "pt"})
    nb = os.path.getsize(fn)
    return layer, is_mtp, {k: fn for k in out}, nb

def main():
    idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
    os.makedirs(OUT, exist_ok=True)
    pairs = list(idx.items())
    wm, total = {}, 0

    # 顶层非层张量（embed/norm/lm_head/mhc_contract/multimax）-- 不含 mtp
    tops = [k for k in idx if not k.startswith("model.layers.") and not k.startswith("model.mtp.")]
    def fetch(k):
        with safe_open(os.path.join(SRC, idx[k]), framework="pt") as f:
            return f.get_tensor(k)
    d = {k: fetch(k).contiguous() for k in tops}
    fn = os.path.join(OUT, "tops.safetensors")
    save_file(d, fn, metadata={"format": "pt"})
    for k in d: wm[k] = fn
    total += os.path.getsize(fn)
    print(f"tops: {len(d)} tensors {os.path.getsize(fn)/2**30:.1f} GiB", flush=True)

    layers = sorted({int(m.group(1)) for k in idx if (m := re.match(r"model\.layers\.(\d+)\.", k))})
    mtps = sorted({int(m.group(1)) for k in idx if (m := re.match(r"model\.mtp\.(\d+)\.", k))})
    jobs = [(l, pairs, SRC, OUT, False) for l in layers] + [(l, pairs, SRC, OUT, True) for l in mtps]
    print(f"jobs={len(jobs)} workers={WORKERS}", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for i, (layer, is_mtp, m_, nb) in enumerate(ex.map(process_layer, jobs), 1):
            wm.update(m_); total += nb
            print(f"[{i}/{len(jobs)}] {'mtp' if is_mtp else 'layer'} {layer}: {nb/2**30:.1f} GiB, "
                  f"cumulative {total/2**30:.1f} GiB", flush=True)

    json.dump({"metadata": {"total_size": total}, "weight_map": wm},
              open(os.path.join(OUT, "model.safetensors.index.json"), "w"))
    cfg = json.load(open(os.path.join(SRC, "config.json")))
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors", "format": "pack-quantized",
        "ignore": ["re:.*mtp.*"],
        "config_groups": {"group_0": {"targets": ["re:.*experts.*"],
            "weights": {"num_bits": 4, "type": "int", "strategy": "group",
                        "group_size": G, "symmetric": False}}}}
    json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=1)
    import shutil
    for f in os.listdir(SRC):
        if f.endswith(".py") or f in ("tokenizer.json", "tokenizer_config.json",
                                      "generation_config.json", "configuration.json"):
            shutil.copy(os.path.join(SRC, f), os.path.join(OUT, f))
    print(f"DONE: {len(wm)} tensors {total/2**30:.1f} GiB", flush=True)

if __name__ == "__main__":
    main()
