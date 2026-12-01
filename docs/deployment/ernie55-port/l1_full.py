"""对全量 W4 产物做 L1 抽检：反解 3 层的专家张量，与 BF16 源比对。"""
import json, os, torch
from safetensors import safe_open
G = 64
ART = "/m/ERNIE-5.5-Flash-Preview-W4"; SRC = "/m/ERNIE-5.5-Flash-Preview-BF16"
am = json.load(open(os.path.join(ART, "model.safetensors.index.json")))["weight_map"]
sm = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
def get(d, m, k):
    with safe_open(os.path.join(d, m[k]), framework="pt") as f:
        return f.get_tensor(k)
def unpack(t):
    u = t.contiguous().view(torch.uint8)
    lo = (u & 0x0F).to(torch.int16); hi = ((u >> 4) & 0x0F).to(torch.int16)
    out = torch.empty((u.shape[0], u.shape[1]*2), dtype=torch.int16)
    out[:, 0::2] = lo; out[:, 1::2] = hi
    return out
for layer in (1, 20, 42):
    for name, refs in (("w13", ("w1","w3")), ("w2", ("w2",))):
        base = f"model.layers.{layer}.block_sparse_moe.experts.routed_experts.{name}"
        q = get(ART, am, base+"_weight_packed"); s = get(ART, am, base+"_weight_scale"); z = get(ART, am, base+"_weight_zero_point")
        errs = []
        for e in (0, 255, 511):
            qe = unpack(q[e].T.contiguous()).float()
            se = s[e].T.float(); ze = unpack(z[e]).T.float()
            dq = ((qe.view(qe.shape[0], -1, G) - ze.unsqueeze(-1)) * se.unsqueeze(-1)).reshape(qe.shape)
            ref = torch.cat([get(SRC, sm, f"model.layers.{layer}.block_sparse_moe.experts.{e}.{k}.weight").float() for k in refs], dim=0)
            if dq.shape != ref.shape:
                print(f"  L{layer} {name} e{e}: SHAPE {tuple(dq.shape)} vs {tuple(ref.shape)}"); continue
            errs.append(((dq-ref).norm()/ref.norm()).item())
        print(f"L{layer} {name}: packed{tuple(q.shape)} rel_err={[f'{x*100:.2f}%' for x in errs]}")
