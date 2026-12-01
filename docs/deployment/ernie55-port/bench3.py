"""Corrected benchmark: per-request latency must be >= max_tokens * step time."""
import argparse, asyncio, json, statistics, time
import aiohttp

FILLER = ("The quick brown fox jumps over the lazy dog. "
          "In a distant valley, engineers measured throughput and latency. ")

def make_prompt(n_tok: int) -> str:
    return (FILLER * (n_tok * 4 // len(FILLER) + 1))[: n_tok * 4]

async def post(session, base, payload):
    t0 = time.perf_counter()
    async with session.post(f"{base}/v1/completions", json=payload) as r:
        body = await r.json()
    dt = time.perf_counter() - t0
    usage = body.get("usage") or {}
    n_out = usage.get("completion_tokens") or payload["max_tokens"]
    text = (body.get("choices") or [{}])[0].get("text") or ""
    return dt, n_out, text

async def case(session, base, model, prompt, max_tokens, conc):
    common = {"model": model, "prompt": prompt, "temperature": 0.0, "ignore_eos": True}
    ttfts = []
    for _ in range(2):
        dt, _n, _t = await post(session, base, {**common, "max_tokens": 1})
        ttfts.append(dt)
    # serial decode measurement: N sequential 8-token requests for a clean per-token rate
    seq = []
    for _ in range(4):
        dt, n_out, _t = await post(session, base, {**common, "max_tokens": max_tokens})
        seq.append((dt, n_out))
    mean_ttft = statistics.mean(ttfts)
    # decode: total output tokens over total time minus ttft share
    decode = sum(n - 1 for _d, n in seq) / max(sum(d - mean_ttft for d, _n in seq), 1e-6)
    t0 = time.perf_counter()
    res = await asyncio.gather(*[post(session, base, {**common, "max_tokens": max_tokens}) for _ in range(conc)])
    wall = time.perf_counter() - t0
    tokens = sum(n for _d, n, _t in res)
    return {"ttft": mean_ttft, "decode_tok_s": decode,
            "throughput_tok_s": tokens / wall,
            "per_req": statistics.mean(d for d, _n, _t in res),
            "sample_text": res[0][2][:24]}

async def main_async(a):
    rows = []
    async with aiohttp.ClientSession() as s:
        for ctx in a.contexts:
            prompt = make_prompt(ctx)
            for conc in a.concurrencies:
                r = await case(s, a.base, a.model, prompt, a.max_tokens, conc)
                r.update(ctx=ctx, conc=conc)
                rows.append(r)
                print(f"ctx={ctx:5d} conc={conc:3d} | TTFT {r['ttft']*1000:7.0f} ms | "
                      f"decode {r['decode_tok_s']:7.1f} tok/s | per-req {r['per_req']:6.2f} s | "
                      f"throughput {r['throughput_tok_s']:7.1f} tok/s | text={r['sample_text']!r}",
                      flush=True)
    print(json.dumps(rows))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18970")
    ap.add_argument("--model", default="/models/Models/ERNIE-5.5-Flash-Base-BF16")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--contexts", type=int, nargs="+", default=[128, 512, 1024])
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[1, 8, 32])
    a = ap.parse_args()
    asyncio.run(main_async(a))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
