"""离线 L1：反解产物的 W4 张量，与 BF16 源逐专家比对。"""
import json, os, torch
from safetensors import safe_open

ART = "/tmp/pilot_w4_2"; SRC = "/models/Models/ERNIE-5.5-Flash-Preview-BF16"; G = 64
wmap = json.load(open(os.path.join(ART, "model.safetensors.index.json")))["weight_map"]
smap = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]

def get(d, m, k):
    with safe_open(os.path.join(d, m[k]), framework="pt") as f:
        return f.get_tensor(k)

def unpack_nibbles(t):
    """[R, C] int32 -> [R, C*8] int16，低 4 位在前。"""
    u = t.contiguous().view(torch.uint8)          # [R, C*4]
    lo = (u & 0x0F).to(torch.int16)
    hi = ((u >> 4) & 0x0F).to(torch.int16)
    out = torch.empty((u.shape[0], u.shape[1] * 2), dtype=torch.int16)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    return out

ok = True
for name, ref_keys in (("w13", ("w1", "w3")), ("w2", ("w2",))):
    base = f"model.layers.1.block_sparse_moe.experts.routed_experts.{name}"
    q = get(ART, wmap, base + "_weight_packed")    # [E, K/8, N]
    s = get(ART, wmap, base + "_weight_scale")     # [E, K/g, N]
    z = get(ART, wmap, base + "_weight_zero_point")# [E, K/g, N/8]
    print(f"{name}: packed{tuple(q.shape)} scale{tuple(s.shape)} zp{tuple(z.shape)} dtype={q.dtype}")
    errs = []
    for e in (0, 7, 200, 511):
        qe = unpack_nibbles(q[e].T.contiguous().contiguous()).float()   # [N, K]  (转置后 [N, K/8]→unpack)
        qe = qe  # [N, K]
        se = s[e].T.float()                          # [N, K/g]
        ze = unpack_nibbles(z[e]).T.float()          # [K/g, N] -> [N, K/g]
        dq = ((qe.view(qe.shape[0], -1, G) - ze.unsqueeze(-1)) * se.unsqueeze(-1)).reshape(qe.shape)
        parts = [get(SRC, smap, f"model.layers.1.block_sparse_moe.experts.{e}.{k}.weight").float() for k in ref_keys]
        ref = torch.cat(parts, dim=0)                # [2I, H] 或 [H, I]
        if dq.shape != ref.shape:
            print(f"  expert {e}: SHAPE MISMATCH dq{tuple(dq.shape)} ref{tuple(ref.shape)}"); ok = False; continue
        errs.append(((dq - ref).norm() / ref.norm()).item())
    if errs:
        print(f"  rel_err: {[f'{x*100:.2f}%' for x in errs]}  mean={sum(errs)/len(errs)*100:.2f}%")
print("OK" if ok else "有问题")
