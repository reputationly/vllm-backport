"""compare.py REF_DIR CAND_DIR  (gsm8k.jsonl, lp_a.json, long_a.json, bench/summary.json)"""
import json, math, os, subprocess, sys
A, B = sys.argv[1], sys.argv[2]
def rows(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
ga, gb = rows(f"{A}/gsm8k.jsonl"), rows(f"{B}/gsm8k.jsonl")
n = min(len(ga), len(gb)); ga, gb = ga[:n], gb[:n]
def acc(g, content_only):
    return sum(r["correct"] and (not content_only or not str(r.get("how","")).startswith("r_")) for r in g)
if n:
    wa = {r["i"] for r in ga if not r["correct"]}; wb = {r["i"] for r in gb if not r["correct"]}
    print(f"GSM8K n={n}: ref {acc(ga,False)} ({acc(ga,True)} content-only, trunc {sum(r['finish']=='length' for r in ga)})"
          f" | cand {acc(gb,False)} ({acc(gb,True)} content-only, trunc {sum(r['finish']=='length' for r in gb)})"
          f" | same_text {sum(x['content']==y['content'] for x,y in zip(ga,gb))} | wrong only_ref {len(wa-wb)} only_cand {len(wb-wa)} both {len(wa&wb)}")
here = os.path.dirname(os.path.abspath(__file__))
for f, tool in (("lp_a.json", "cmp_lp.py"), ("long_a.json", "cmp_long.py")):
    if os.path.exists(f"{A}/{f}") and os.path.exists(f"{B}/{f}"):
        out = subprocess.run([sys.executable, f"{here}/{tool}", f"{A}/{f}", f"{B}/{f}"], capture_output=True, text=True).stdout
        keep = [l for l in out.splitlines() if l.startswith(("L2", "mean|", "PPL 变化", "40000", "120000"))]
        print(f"{f}: " + " || ".join(keep))
for d, tag in ((A, "ref"), (B, "cand")):
    p = f"{d}/bench/summary.json"
    if os.path.exists(p):
        s = json.load(open(p)); pf = s.get("perf", {}).get("1m", {}); t = s.get("text", {})
        print(f"bench {tag}: 1m ttft {pf.get('ttft_s')} tpot {pf.get('tpot_ms')} | gsm50 {s.get('acc')} | niah " +
              ", ".join(f"{k}:{v.get('correct')} ttft {v.get('ttft_s')}" for k, v in t.items()))
