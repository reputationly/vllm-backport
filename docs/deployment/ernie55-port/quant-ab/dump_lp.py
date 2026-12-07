"""把一个 endpoint 的 logprobs/PPL 落盘，便于两次运行后离线对比。"""
import json, sys, argparse
from acc_harness import top_logprobs, ppl

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ppl-text", default=None)
a = ap.parse_args()
prompts = [json.loads(l)["prompt"] for l in open(a.prompts) if l.strip()]
out = []
for i, p in enumerate(prompts):
    out.append({"i": i, "prompt": p[:64], "top": top_logprobs(a.base, a.model, p, 5)})
    if (i + 1) % 20 == 0:
        print(f"  {i+1}/{len(prompts)}", flush=True)
res = {"model": a.model, "items": out}
if a.ppl_text:
    text = open(a.ppl_text).read()
    r = ppl(a.base, a.model, text)
    res["ppl"] = r
    print("ppl:", r, flush=True)
json.dump(res, open(a.out, "w"))
print("saved", a.out, flush=True)
