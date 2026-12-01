"""正式吞吐/延迟测量：关闭思考、固定输出长度、多并发。"""
import concurrent.futures as cf
import json, time, urllib.request

BASE = "http://127.0.0.1:19350"; MODEL = "ernie55-preview"

def ask(n_out=256, prompt="Write a detailed paragraph about the history of computing."):
    p = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
         "max_tokens": n_out, "temperature": 0.0,
         "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(p).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        b = json.loads(r.read())
    return time.perf_counter() - t0, (b.get("usage") or {}).get("completion_tokens", 0)

# 单流 decode
dts, toks = [], []
for _ in range(3):
    dt, n = ask(128)
    dts.append(dt); toks.append(n)
decode = sum(toks) / sum(dts)
print(f"单流: {sum(dts)/3:.2f}s/请求, {sum(toks)/sum(dts):.1f} tok/s (输出 {toks[0]} tok)")

for conc in (8, 32):
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(conc) as ex:
        rs = list(ex.map(lambda _: ask(128), range(conc)))
    wall = time.perf_counter() - t0
    total = sum(n for _d, n in rs)
    print(f"并发 {conc}: wall={wall:.1f}s, 吞吐={total/wall:.1f} tok/s, 单请求均值={sum(d for d,_n in rs)/conc:.1f}s")
