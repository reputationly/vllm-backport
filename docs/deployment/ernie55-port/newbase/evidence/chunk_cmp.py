import json, sys, urllib.request
A, B, MODEL, PROMPT_FILE, NTOK = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
text = open(PROMPT_FILE).read()
def call(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())
tok = call(A + "/tokenize", {"model": MODEL, "prompt": text})["tokens"][:NTOK]
def plp(url):
    d = call(url + "/v1/completions", {"model": MODEL, "prompt": tok, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0})
    out = []
    for i, e in enumerate(d["choices"][0]["prompt_logprobs"]):
        if e is None: out.append(None); continue
        out.append(e[str(tok[i])]["logprob"])
    return out
runs = {"A": plp(A), "B": plp(B), "A2": plp(A)}
def cmp(x, y):
    d = [abs(a - b) for a, b in zip(x, y) if a is not None and b is not None]
    return d
for name, (x, y) in {"A_vs_B": (runs["A"], runs["B"]), "A_vs_A2": (runs["A"], runs["A2"])}.items():
    d = cmp(x, y); n = len(d)
    print(name, f"n={n} mean={sum(d)/n:.4e} max={max(d):.3f} frac>0.05={sum(v>0.05 for v in d)/n:.4%} frac>0.2={sum(v>0.2 for v in d)/n:.4%}")
    if name == "A_vs_B":
        for s in range(0, n, 2048):
            seg = d[s:s+2048]
            print(f"  bin {s:6d}-{s+len(seg)-1:6d} mean={sum(seg)/len(seg):.4e} frac>0.05={sum(v>0.05 for v in seg)/len(seg):.3%}")
lp = [v for v in runs["A"] if v is not None]
print("mean logprob A", sum(lp)/len(lp))
