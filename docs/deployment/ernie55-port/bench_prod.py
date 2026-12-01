"""Same protocol as bench3.py, but for the GPUStack production endpoint."""
import argparse, asyncio, json, statistics, time
import aiohttp

FILLER = ("The quick brown fox jumps over the lazy dog. "
          "In a distant valley, engineers measured throughput and latency. ")

def make_prompt(n_tok: int) -> str:
    return (FILLER * (n_tok * 4 // len(FILLER) + 1))[: n_tok * 4]

async def post(session, base, model, prompt, max_tokens, key):
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
               "temperature": 0.0, "ignore_eos": True, "min_tokens": max_tokens}
    hdr = {"Authorization": f"Bearer {key}"}
    t0 = time.perf_counter()
    async with session.post(f"{base}/v1/completions", json=payload, headers=hdr) as r:
        body = await r.json()
    dt = time.perf_counter() - t0
    if "choices" not in body:
        raise RuntimeError(str(body)[:200])
    usage = body.get("usage") or {}
    n_out = usage.get("completion_tokens") or max_tokens
    return dt, n_out, (body["choices"][0].get("text") or "")[:24]

async def case(session, base, model, key, prompt, max_tokens, conc):
    ttfts = []
    for _ in range(2):
        dt, _n, _t = await post(session, base, model, prompt, 1, key)
        ttfts.append(dt)
    seq = []
    for _ in range(3):
        seq.append(await post(session, base, model, prompt, max_tokens, key))
    ttft = statistics.mean(ttfts)
    decode = sum(max(n - 1, 1) for _d, n, _t in seq) / max(sum(max(d - ttft, 1e-3) for d, _n, _t in seq), 1e-3)
    t0 = time.perf_counter()
    res = await asyncio.gather(*[post(session, base, model, prompt, max_tokens, key) for _ in range(conc)])
    wall = time.perf_counter() - t0
    return {"ttft": ttft, "decode": decode,
            "per_req": statistics.mean(d for d, _n, _t in res),
            "throughput": sum(n for _d, n, _t in res) / wall,
            "text": res[0][2]}

async def main_async(a):
    rows = []
    async with aiohttp.ClientSession() as s:
        for ctx in a.contexts:
            p = make_prompt(ctx)
            for conc in a.concurrencies:
                r = await case(s, a.base, a.model, a.key, p, a.max_tokens, conc)
                r.update(ctx=ctx, conc=conc)
                rows.append(r)
                print(f"ctx={ctx:5d} conc={conc:3d} | TTFT {r['ttft']*1000:7.0f} ms | "
                      f"decode {r['decode']:7.1f} tok/s | per-req {r['per_req']:6.2f} s | "
                      f"throughput {r['throughput']:7.1f} tok/s | text={r['text']!r}", flush=True)
    print(json.dumps(rows))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://10.0.0.203")
    ap.add_argument("--model", default="deepseek-v4-1-flash")
    ap.add_argument("--key", required=True)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--contexts", type=int, nargs="+", default=[128, 512, 1024])
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8])
    a = ap.parse_args()
    asyncio.run(main_async(a))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
