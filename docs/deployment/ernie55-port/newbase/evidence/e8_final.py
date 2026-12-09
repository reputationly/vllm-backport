import json, statistics, threading, time, urllib.request, uuid
import os, sys
HOST=os.getenv("E8_HOST","10.0.0.229"); PORT=int(os.getenv("E8_PORT","19860"))
def one(prompt_tokens, out=64, res=None):
    word="The quick brown fox jumps over the lazy dog. "
    # Unique prefix per request so prefix caching cannot shortcut the prefill.
    prompt=f"request {uuid.uuid4()} " + word*max(1,prompt_tokens//9)
    body=json.dumps({"model":"ernie55","prompt":prompt,"max_tokens":out,"temperature":0,"stream":True}).encode()
    req=urllib.request.Request(f"http://{HOST}:{PORT}/v1/completions",data=body,headers={"Content-Type":"application/json"})
    t0=time.perf_counter(); ttft=None; times=[]
    with urllib.request.urlopen(req,timeout=1800) as resp:
        for raw in resp:
            line=raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            if not json.loads(line[5:].strip())["choices"][0].get("text"): continue
            now=time.perf_counter()
            if ttft is None: ttft=now-t0
            times.append(now)
    gaps=[b-a for a,b in zip(times,times[1:])]
    res.append((ttft, statistics.mean(gaps) if gaps else float("nan")))
def run(prompt_tokens, conc):
    res=[]; ths=[threading.Thread(target=one,args=(prompt_tokens,64,res)) for _ in range(conc)]
    for t in ths: t.start()
    for t in ths: t.join()
    ttfts=[r[0] for r in res]; tpots=[r[1] for r in res if r[1]==r[1]]
    print(f"c={conc:2d} prompt~{prompt_tokens:6d}  n={len(res)}  TTFT_mean={statistics.mean(ttfts):7.3f}s "
          f"max={max(ttfts):7.3f}s  TPOT_mean={statistics.mean(tpots)*1000:6.1f}ms", flush=True)
import os
for conc in (1, 8):
    for pt in (2048, 32768):
        run(pt, conc)
print("tag:", os.getenv("E8_TAG", "unnamed"), flush=True)
