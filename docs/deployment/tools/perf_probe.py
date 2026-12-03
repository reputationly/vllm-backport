"""Measure serving latency/throughput for a fixed workload.

Reports TTFT, TPOT and output-token throughput per concurrency level so a
candidate image can be compared against the recorded production numbers with
the same prompts and the same request shape.

Usage:
    python3 perf_probe.py out.json --url http://127.0.0.1:8000/v1/chat/completions \
        --model qwen3.8-flash-fp8 --concurrency 1 4 --requests 8 --max-tokens 256
"""

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request

PROMPTS = [
    "解释一下什么是前缀缓存，两句话。",
    "用 Python 写一个函数，判断字符串是否为回文，并解释复杂度。",
    "把这句话翻译成英文：显存不足时，调度器会优先驱逐最久未使用的序列。",
    "从 1 数到 50，用逗号分隔。",
    "简述 PagedAttention 相比连续 KV cache 的两个优势。",
    "给出一段 SQL，查询每个用户最近一次下单时间。",
    "解释 MoE 模型中 expert parallel 的通信开销来源。",
    "写一个 3 行的 bash 脚本，统计当前目录下文件数量。",
]


def one_request(url, model, prompt, max_tokens, timeout):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    ttft = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                tokens += 1
    total = time.perf_counter() - t0
    tpot = (total - (ttft or 0)) / max(tokens - 1, 1)
    return {"ttft": ttft, "total": total, "tokens": tokens, "tpot": tpot}


def run_level(url, model, concurrency, requests, max_tokens, timeout):
    results = []
    lock = threading.Lock()
    work = list(range(requests))

    def worker():
        while True:
            with lock:
                if not work:
                    return
                idx = work.pop()
            prompt = PROMPTS[idx % len(PROMPTS)]
            try:
                r = one_request(url, model, prompt, max_tokens, timeout)
            except Exception as exc:  # noqa: BLE001 - probe reports failures
                r = {"error": f"{type(exc).__name__}: {exc}"}
            with lock:
                results.append(r)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    ok = [r for r in results if "error" not in r]
    errors = [r["error"] for r in results if "error" in r]
    out = {
        "concurrency": concurrency,
        "requests": requests,
        "errors": len(errors),
        "wall_s": round(wall, 3),
        "output_tokens_per_s": round(sum(r["tokens"] for r in ok) / wall, 2)
        if wall
        else 0,
    }
    if ok:
        for key in ("ttft", "tpot", "total"):
            vals = [r[key] for r in ok if r[key] is not None]
            if vals:
                out[f"{key}_mean"] = round(statistics.fmean(vals), 4)
                out[f"{key}_p50"] = round(statistics.median(vals), 4)
    if errors:
        out["error_sample"] = errors[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument(
        "--url", default="http://127.0.0.1:8000/v1/chat/completions"
    )
    ap.add_argument("--model", default="qwen3.8-flash-fp8")
    ap.add_argument("--concurrency", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--requests", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    report = {"model": args.model, "levels": []}
    for c in args.concurrency:
        level = run_level(
            args.url, args.model, c, args.requests, args.max_tokens, args.timeout
        )
        report["levels"].append(level)
        print(json.dumps(level, ensure_ascii=False))
        sys.stdout.flush()
    with open(args.out, "w") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
