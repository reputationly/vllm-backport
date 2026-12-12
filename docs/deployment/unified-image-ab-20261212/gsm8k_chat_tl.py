"""GSM8K chat eval (greedy, thinking on). Usage: gsm8k_chat.py BASE MODEL DATA.jsonl OUT.jsonl N CONC"""
import concurrent.futures as cf, json, os, re, sys, time, urllib.request
BASE, MODEL, DATA, OUT, N, CONC = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
SUFFIX = "\n\nSolve the problem step by step. End your reply with a final line of the form '#### <number>'."
NUM = r"-?\d[\d,]*(?:\.\d+)?"

def norm(s):
    try:
        v = float(s.replace(",", "").rstrip("."))
        return int(v) if v == int(v) else v
    except ValueError:
        return None

def extract(text):
    m = re.findall(r"####\s*\$?\s*(" + NUM + ")", text)
    if m: return norm(m[-1]), "hash"
    m = re.findall(r"\\boxed\{\s*\$?(" + NUM + ")", text)
    if m: return norm(m[-1]), "boxed"
    m = re.findall(NUM, text)
    return (norm(m[-1]), "last") if m else (None, "none")

def run(i, item):
    body = {"model": MODEL, "messages": [{"role": "user", "content": item["question"] + SUFFIX}],
            "max_tokens": int(os.environ.get("MAXTOK","2048")), "temperature": 0,
            "chat_template_kwargs": {"thinking": os.environ.get("THINKING","0") == "1", "enable_thinking": os.environ.get("THINKING","0") == "1"}}
    if os.environ.get("TOPLEVEL_THINKING") == "1":
        body["thinking"] = {"type": "enabled" if os.environ.get("THINKING","0") == "1" else "disabled"}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    ch = d["choices"][0]; msg = ch.get("message") or {}; content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    gold = norm(item["answer"].split("####")[-1].strip())
    pred, how = extract(content)
    if pred is None and reasoning:
        pred, how = extract(reasoning); how = "r_" + how
    return {"i": i, "gold": gold, "pred": pred, "how": how, "correct": pred is not None and pred == gold,
            "finish": ch.get("finish_reason"), "ctok": d["usage"]["completion_tokens"],
            "sec": round(time.time() - t0, 1), "content": content, "reasoning_len": len(reasoning)}

items = [json.loads(l) for l in open(DATA)][:N]
t0 = time.time(); res = []
with cf.ThreadPoolExecutor(CONC) as ex:
    for r in cf.as_completed([ex.submit(run, i, it) for i, it in enumerate(items)]):
        res.append(r.result())
        if len(res) % 25 == 0:
            print(f"{len(res)}/{len(items)} acc={sum(x['correct'] for x in res)}/{len(res)} {time.time()-t0:.0f}s", flush=True)
res.sort(key=lambda x: x["i"])
with open(OUT, "w") as f:
    for r in res: f.write(json.dumps(r, ensure_ascii=False) + "\n")
c = sum(r["correct"] for r in res)
print(json.dumps({"n": len(res), "correct": c, "acc": round(c / len(res), 4),
                  "truncated": sum(r["finish"] == "length" for r in res), "no_number": sum(r["pred"] is None for r in res),
                  "how": {k: sum(r["how"] == k for r in res) for k in sorted({r["how"] for r in res})},
                  "mean_ctok": round(sum(r["ctok"] for r in res) / len(res)), "wall_s": round(time.time() - t0)}))
