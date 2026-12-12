import json, re, sys
def rows(f): return [json.loads(l) for l in open(f)]
def dec(f):
    r = rows(f); tp = [x["tpot_ms"] for x in r]
    return f"n={len(r)} tpot_mean={sum(tp)/len(tp):.2f}ms agg={sum(x['completion_tokens'] for x in r)/max(x['total_s'] for x in r):.1f}tok/s"
def met(f):
    m = {}
    for l in open(f):
        if l.startswith("#"): continue
        mm = re.match(r'(vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)(_per_pos)?_total)\{([^}]*)\} ([\d.e+]+)', l)
        if mm:
            pos = re.search(r'position="(\d+)"', mm.group(4))
            m[(mm.group(1), pos.group(1) if pos else None)] = float(mm.group(5))
    return m
def acc(S, a, b):
    x, y = met(f"{S}/metrics_{a}.txt"), met(f"{S}/metrics_{b}.txt")
    d = {k: y.get(k, 0) - x.get(k, 0) for k in y}
    nd = d.get(("vllm:spec_decode_num_drafts_total", None), 0); na = d.get(("vllm:spec_decode_num_accepted_tokens_total", None), 0)
    pos = [d[k] / nd for k in sorted(k for k in d if k[0].endswith("per_pos_total"))] if nd else []
    return f"drafts={nd:.0f} mean_accept_len={1 + na / nd:.3f} per_pos={[round(p, 3) for p in pos]}" if nd else "no spec metrics"
S = sys.argv[1]
for c in (1, 8): print(f"{S} c{c}:", dec(f"{S}/decode_c{c}.jsonl"), "|", acc(S, f"before_c{c}", f"after_c{c}"))
print(f"{S} gsm:", acc(S, "before_gsm", "after_gsm"))
a, b, c = rows("V1/gsm8k.jsonl"), rows("V1/gsm8k_b.jsonl"), rows(f"{S}/gsm8k.jsonl")
print(f"{S} gsm same_text vs V1a={sum(p['content']==q['content'] for p,q in zip(a,c))} vs V1b={sum(p['content']==q['content'] for p,q in zip(b,c))} "
      f"wrong={[q['i'] for q in c if not q['correct']]} trunc={[q['i'] for q in c if q['finish']=='length']}")
