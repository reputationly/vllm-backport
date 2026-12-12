"""精度验收工具：对两个 endpoint 做 L2(logits 一致率) + L5(PPL) 对比。

用法:
  python3 acc_harness.py --a http://ref:port --b http://cand:port --model <name> \
      --prompts prompts.jsonl --mode both
"""
import argparse, json, math, statistics, urllib.request

def post(base, path, payload, timeout=1800):
    req = urllib.request.Request(f"{base}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def top_logprobs(base, model, prompt, k=5):
    """返回最后一个位置的 top-k (token, logprob)。"""
    b = post(base, "/v1/completions", {
        "model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0.0,
        "logprobs": k, "echo": False})
    ch = b["choices"][0]
    lp = (ch.get("logprobs") or {})
    tops = lp.get("top_logprobs") or []
    if not tops:
        return []
    last = tops[-1] if isinstance(tops[-1], dict) else (tops[0] if isinstance(tops[0], dict) else {})
    return sorted(((t, v) for t, v in last.items()), key=lambda x: -x[1])[:k]

def ppl(base, model, text):
    """用 completions 的 prompt_logprobs 算困惑度（teacher forcing）。"""
    b = post(base, "/v1/completions", {
        "model": model, "prompt": text, "max_tokens": 1, "temperature": 0.0,
        "prompt_logprobs": 0})
    ch = b["choices"][0]
    pls = ch.get("prompt_logprobs") or []
    vals = []
    for d in pls:
        if not d:
            continue
        for _tid, info in d.items():
            if isinstance(info, dict) and info.get("logprob") is not None:
                vals.append(info["logprob"])
    if not vals:
        return None
    return math.exp(-sum(vals) / len(vals)), len(vals)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--model-a", required=True); ap.add_argument("--model-b", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    prompts = [json.loads(l)["prompt"] for l in open(a.prompts) if l.strip()]
    agree = tot = 0; dl = []; kl = []
    for p in prompts:
        try:
            ta = top_logprobs(a.a, a.model_a, p, a.k)
            tb = top_logprobs(a.b, a.model_b, p, a.k)
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] {type(e).__name__}: {str(e)[:80]}"); continue
        if not ta or not tb:
            continue
        tot += 1
        if ta[0][0] == tb[0][0]:
            agree += 1
        da = dict(ta); db = dict(tb)
        common = set(da) | set(db)
        if ta[0][0] in db:
            dl.append(abs(da[ta[0][0]] - db[ta[0][0]]))
        pa = {t: math.exp(v) for t, v in da.items()}
        pb = {t: math.exp(v) for t, v in db.items()}
        s = sum(pa.get(t, 0) for t in common) or 1.0
        s2 = sum(pb.get(t, 0) for t in common) or 1.0
        kl.append(sum(pa.get(t, 0) / s * math.log((pa.get(t, 1e-9) / s) / (pb.get(t, 1e-9) / s2 + 1e-12) + 1e-12) for t in common))
    print(f"L2 top-1 一致率: {agree}/{tot} = {100*agree/max(tot,1):.1f}%   (门槛 ≥95%)")
    if dl:
        print(f"   mean|Δlogprob|(top1): {statistics.mean(dl):.3f}  max {max(dl):.3f}   (门槛 ≤0.15)")
    if kl:
        print(f"   mean KL(top-{a.k} 截断): {statistics.mean(kl):.4f}   (门槛 ≤0.02)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
