import json, time, urllib.request, importlib.util
spec = importlib.util.spec_from_file_location("lb", "/tmp/longctx_bench.py")
lb = importlib.util.module_from_spec(spec); spec.loader.exec_module(lb)
BASE = "http://127.0.0.1:19380"; MODEL = "ernie55-preview"
prompt = lb.build(int(524288 * 2.8), salt=12345)
body = {"model": MODEL, "prompt": prompt, "max_tokens": 128, "temperature": 0.0,
        "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}}
req = urllib.request.Request(f"{BASE}/v1/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.perf_counter(); ttft=None; n=0; usage={}; stamps=[]
with urllib.request.urlopen(req, timeout=7200) as r:
    for raw in r:
        line = raw.decode("utf-8","ignore").strip()
        if not line.startswith("data:"): continue
        d = line[5:].strip()
        if d == "[DONE]": break
        try: o = json.loads(d)
        except Exception: continue
        if o.get("usage"): usage = o["usage"]
        if o.get("choices"):
            now = time.perf_counter()
            if ttft is None: ttft = now - t0
            n += 1; stamps.append(now)
total = time.perf_counter() - t0
ctok = usage.get("completion_tokens") or n
win = total - ttft
print(f"512K: TTFT={ttft:.2f}s prefill={usage.get('prompt_tokens',0)/ttft:,.0f} tok/s "
      f"decode={(ctok-1)/max(win,1e-9):.1f} tok/s ctok={ctok}")
