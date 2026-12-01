"""Cold 1M-token request: measure TTFT, prefill throughput, decode speed."""
import argparse
import json
import time

import requests

PARAS = [
    "The history of computing begins with mechanical calculators and moves through relay machines, "
    "vacuum tubes, discrete transistors, and integrated circuits. Each transition reduced cost per "
    "operation and made new classes of problems tractable. Engineers measured progress in clock speed "
    "for decades, then in parallelism once single-core frequency growth stalled.",
    "In distributed systems, the central difficulty is not moving bytes but agreeing on their meaning. "
    "Clocks drift, messages are delayed or duplicated, and processes fail independently. Protocols such "
    "as Paxos and Raft trade simplicity for safety, while their implementations must still handle "
    "membership changes, snapshots, and leader elections under load.",
    "Rainfall patterns in temperate zones depend on the interaction of warm ocean currents, prevailing "
    "winds, and topography. Meteorologists model these interactions with grid resolutions measured in "
    "kilometres, and the resulting forecasts remain probabilistic because small perturbations in initial "
    "conditions grow quickly in a chaotic atmosphere.",
    "A language model learns statistical regularities from text. Early n-gram models captured local "
    "context, recurrent networks extended the window gradually, and attention mechanisms removed the "
    "recurrent bottleneck entirely. Modern systems route tokens through mixtures of expert subnetworks, "
    "keeping computation per token modest while scaling total parameters.",
    "When a team designs a storage engine, the write path usually dominates the difficulty. Log-structured "
    "merges avoid random writes but amplify reads and require compaction. B-tree variants offer predictable "
    "latency, at the cost of careful page management. Durability guarantees always arrive with an explicit "
    "synchronisation bill.",
]


def build_text(target_tokens: int, chars_per_token: float = 4.0) -> str:
    target_chars = int(target_tokens * chars_per_token)
    out = []
    n = 0
    i = 0
    while n < target_chars:
        para = PARAS[i % len(PARAS)]
        out.append(f"Section {i + 1}. {para}")
        n += len(para) + 20
        i += 1
    return "\n\n".join(out)[:target_chars]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:19000")
    ap.add_argument("--model", default="/models/Models/ERNIE-5.5-Flash-Base-BF16")
    ap.add_argument("--target-tokens", type=int, default=1_000_000)
    ap.add_argument("--max-tokens", type=int, default=32)
    args = ap.parse_args()

    prompt = build_text(args.target_tokens)
    print(f"prompt chars: {len(prompt):,}", flush=True)
    payload = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
    }
    t0 = time.perf_counter()
    ttft = None
    n_chunks = 0
    usage = {}
    with requests.post(f"{args.base}/v1/completions", json=payload, stream=True, timeout=7200) as r:
        for raw in r.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8", "ignore")
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("choices"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                    print(f"TTFT: {ttft:.2f} s", flush=True)
                n_chunks += 1
    total = time.perf_counter() - t0
    ptok = usage.get("prompt_tokens") or args.target_tokens
    ctok = usage.get("completion_tokens") or n_chunks
    print(f"prompt_tokens: {ptok:,}")
    print(f"completion_tokens: {ctok}")
    print(f"TTFT: {ttft:.2f} s  → prefill {ptok/ttft:,.0f} tok/s" if ttft else "TTFT: n/a")
    if ttft and ctok > 1:
        print(f"decode: {(ctok-1)/max(total-ttft,1e-6):.1f} tok/s")
    print(f"total: {total:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
