"""TTFT / decode / throughput via non-streaming requests (robust to SSE quirks)."""

import argparse
import asyncio
import json
import statistics
import time

import aiohttp

FILLER = (
    "The quick brown fox jumps over the lazy dog. "
    "In a distant valley, engineers measured throughput and latency. "
)


def make_prompt(approx_tokens: int) -> str:
    return (FILLER * (approx_tokens * 4 // len(FILLER) + 1))[: approx_tokens * 4]


async def post(session, base, payload):
    t0 = time.perf_counter()
    async with session.post(f"{base}/v1/completions", json=payload) as r:
        body = await r.json()
    dt = time.perf_counter() - t0
    usage = body.get("usage") or {}
    n_out = usage.get("completion_tokens") or payload["max_tokens"]
    return dt, n_out


async def case(base, model, prompt, max_tokens, conc):
    common = {"model": model, "prompt": prompt, "temperature": 0.0, "ignore_eos": True}
    async with aiohttp.ClientSession() as s:
        # warmup
        await post(s, base, {**common, "max_tokens": 1})
        # TTFT via 1-token requests (serial)
        ttfts = []
        for _ in range(3):
            dt, _n = await post(s, base, {**common, "max_tokens": 1})
            ttfts.append(dt)
        # decode speed via max_tokens requests (serial)
        dt_full, n_full = await post(s, base, {**common, "max_tokens": max_tokens})
        decode = (n_full - 1) / max(dt_full - statistics.mean(ttfts), 1e-6)
        # throughput at concurrency
        t0 = time.perf_counter()
        res = await asyncio.gather(
            *[post(s, base, {**common, "max_tokens": max_tokens}) for _ in range(conc)]
        )
        wall = time.perf_counter() - t0
        tokens = sum(r[1] for r in res)
    return {
        "ttft": statistics.mean(ttfts),
        "decode_tok_s": decode,
        "throughput_tok_s": tokens / wall,
        "per_req_latency": statistics.mean(r[0] for r in res),
        "wall": wall,
    }


async def main_async(a):
    rows = []
    for ctx in a.contexts:
        prompt = make_prompt(ctx)
        for conc in a.concurrencies:
            r = await case(a.base, a.model, prompt, a.max_tokens, conc)
            r.update(ctx=ctx, conc=conc)
            rows.append(r)
            print(
                f"ctx={ctx:5d} conc={conc:3d} | TTFT {r['ttft']*1000:7.0f} ms | "
                f"decode {r['decode_tok_s']:7.1f} tok/s | "
                f"per-req {r['per_req_latency']:6.2f} s | "
                f"throughput {r['throughput_tok_s']:7.1f} tok/s",
                flush=True,
            )
    print(json.dumps(rows))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18900")
    ap.add_argument("--model", default="/models/Models/ERNIE-5.5-Flash-Base-FP8")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--contexts", type=int, nargs="+", default=[128, 512, 1024, 2048])
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 8])
    args = ap.parse_args()
    asyncio.run(main_async(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
