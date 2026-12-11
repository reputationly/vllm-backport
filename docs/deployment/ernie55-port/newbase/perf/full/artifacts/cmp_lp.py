"""对比两份 logprobs 落盘：top-1 一致率、|Δlogprob|、KL(top-5)。"""
import json, math, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
agree = tot = 0; dl = []; kls = []
for x, y in zip(a["items"], b["items"]):
    ta = dict(x["top"]); tb = dict(y["top"])
    if not ta or not tb:
        continue
    tot += 1
    ka = max(ta, key=ta.get); kb = max(tb, key=tb.get)
    if ka == kb:
        agree += 1
        dl.append(abs(ta[ka] - tb.get(ka, -30.0)))
    ja = [k for k, _ in sorted(ta.items(), key=lambda z: -z[1])[:5]]
    jb = [k for k, _ in sorted(tb.items(), key=lambda z: -z[1])[:5]]
    keys = set(ja) | set(jb)
    pa = {k: math.exp(ta.get(k, -30.0)) for k in keys}; sa = sum(pa.values()) or 1
    pb = {k: math.exp(tb.get(k, -30.0)) for k in keys}; sb = sum(pb.values()) or 1
    kl = sum((pa[k]/sa) * math.log((pa[k]/sa) / (pb[k]/sb)) for k in keys if pa[k] > 0)
    kls.append(kl)
print(f"L2 top-1 一致率: {agree}/{tot} = {100*agree/max(tot,1):.1f}%   (门槛 >=95%)")
print(f"mean|dlogprob|(top1): {sum(dl)/max(len(dl),1):.4f}  max {max(dl) if dl else 0:.4f}   (门槛 <=0.15)")
print(f"mean KL(top-5): {sum(kls)/max(len(kls),1):.4f}   (门槛 <=0.02)")
print(f"PPL  ref={a.get('ppl')}  cand={b.get('ppl')}")
if a.get("ppl") and b.get("ppl"):
    p0, p1 = a["ppl"][0], b["ppl"][0]
    print(f"PPL 变化: {100*(p1-p0)/p0:+.2f}%")
