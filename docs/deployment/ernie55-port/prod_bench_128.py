"""与 ERNIE 完全相同的测试条件：128-token 输出窗口，512K/1M 冷请求 + 短上下文性能。"""
import json, time, urllib.request, importlib.util, concurrent.futures as cf
spec = importlib.util.spec_from_file_location("lb", "/tmp/longctx_bench.py")
lb = importlib.util.module_from_spec(spec); spec.loader.exec_module(lb)

BASE = "http://10.0.0.203"; MODEL = "minimax-m3.1-flash"
KEY = "gpustack_8253d27d27c9ca15_42f83c01cfaaec807d063ea037c3c956"

def call(prompt, max_tokens):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
            "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"{BASE}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    t0 = time.perf_counter(); ttft = None; n = 0; usage = {}; stamps = []
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                o = json.loads(d)
            except Exception:
                continue
            if o.get("usage"):
                usage = o["usage"]
            if o.get("choices"):
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                n += 1
                stamps.append(now)
    total = time.perf_counter() - t0
    step = (stamps[-1] - stamps[0]) / max(len(stamps) - 1, 1) if len(stamps) > 1 else 0
    return {"ttft": ttft or 0, "total": total, "ctok": usage.get("completion_tokens") or n,
            "ptok": usage.get("prompt_tokens"), "step": step, "cached": usage.get("prompt_tokens_details")}

print("=== 长上下文（128 token 输出） ===", flush=True)
for toks in (524288, 1000000):
    p = lb.build(int(toks * 2.8), salt=toks % 9971)
    r = call(p, 128)
    win = r["total"] - r["ttft"]
    print(f"{toks//1024}K: prompt={r['ptok']} TTFT={r['ttft']:.2f}s ctok={r['ctok']} "
          f"window={win:.2f}s decode={(r['ctok']-1)/max(win,1e-9):.1f} tok/s "
          f"step={r['step']*1000:.1f}ms cached={r['cached']}", flush=True)

print("\n=== 短上下文（128 token 输出） ===", flush=True)
short = "Write a detailed paragraph about the history of computing."
r = call(short, 128)
win = r["total"] - r["ttft"]
print(f"单流: {r['total']:.2f}s decode={(r['ctok']-1)/max(win,1e-9):.1f} tok/s step={r['step']*1000:.1f}ms", flush=True)
for conc in (8,):
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(conc) as ex:
        rs = list(ex.map(lambda _: call(short, 128), range(conc)))
    wall = time.perf_counter() - t0
    tot = sum(x["ctok"] for x in rs)
    print(f"并发 {conc}: wall={wall:.1f}s 吞吐={tot/wall:.1f} tok/s", flush=True)
