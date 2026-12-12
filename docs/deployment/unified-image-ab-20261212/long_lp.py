"""Prompt logprobs on long natural text. Usage: long_lp.py BASE MODEL OUT.json [nchars,...]"""
import json, sys, urllib.request
BASE, MODEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SIZES = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "40000,120000").split(",")]
items = [json.loads(l) for l in open("gsm8k_test.jsonl")][300:]
corpus = "".join(f"Question: {x['question']}\nAnswer: {x['answer']}\n\n" for x in items)
res = {}
for n in SIZES:
    body = {"model": MODEL, "prompt": corpus[:n], "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    lps = []
    for e in d["choices"][0]["prompt_logprobs"] or []:
        if not e: lps.append(None); continue
        v = list(e.values())[0]
        lps.append(v["logprob"] if isinstance(v, dict) else v)
    res[str(n)] = lps
    print(n, "tokens", len(lps), flush=True)
json.dump(res, open(OUT, "w"))
