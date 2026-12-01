"""用更长输出（128 tok）重测 decode，避免 15-token 窗口的测量噪声。"""
import json, time, urllib.request, importlib.util
spec = importlib.util.spec_from_file_location("lb", "/tmp/longctx_bench.py")
lb = importlib.util.module_from_spec(spec); spec.loader.exec_module(lb)

BASE = "http://127.0.0.1:19350"; MODEL = "ernie55-preview"
for toks in (524288, 1000000):
    prompt = lb.build(int(toks * 2.8), salt=toks % 9973)
    body = {"model": MODEL, "prompt": prompt, "max_tokens": 128, "temperature": 0.0,
            "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"{BASE}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; n = 0; usage = {}
    stamps = []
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
    ptok = usage.get("prompt_tokens")
    ctok = usage.get("completion_tokens") or n
    window = total - ttft
    per_step = (stamps[-1] - stamps[0]) / max(len(stamps) - 1, 1) if len(stamps) > 1 else 0
    print(f"{toks//1024}K: prompt={ptok} TTFT={ttft:.2f}s chunks={n} ctok={ctok} "
          f"window={window:.2f}s decode={(ctok-1)/max(window,1e-9):.1f} tok/s "
          f"step={per_step*1000:.1f}ms/step", flush=True)
