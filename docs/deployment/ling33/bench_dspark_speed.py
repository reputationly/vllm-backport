#!/usr/bin/env python3
"""DSpark generation-speed gate: streaming chat, concurrency, acceptance deltas.

Python standard library only.  Example:
  python3 bench_dspark_speed.py --url http://HOST:PORT --model NAME --key-file FILE \
      --concurrency 1 --requests 1 --max-tokens 1500 --out result.json
"""

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import time
import urllib.request

PROMPT = (
    "请用中文写一篇约1300字的分析文章，题目是《技术标准与创新的关系》。"
    "要求：有引言、三个相互独立的分论点、结论；论证结合具体例子；"
    "段落清晰，不使用列表或表格，全文约1300字，最后不要再加任何说明。"
)
METRICS = {
    "drafts": "vllm:spec_decode_num_drafts_total",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
    "verified_tokens": "vllm:spec_decode_num_verified_tokens_total",
}


def metrics(base_url, model):
    text = (
        urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=30)
        .read()
        .decode()
    )
    out = {}
    for name, metric in METRICS.items():
        pat = re.compile(r"^" + re.escape(metric) + r"\{[^}]*\}\s+([0-9.eE+-]+)$", re.M)
        vals = [float(x) for x in pat.findall(text)]
        out[name] = sum(vals)
    return out


def one(url, model, key, max_tokens, timeout=3600):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": float(os.environ.get("BENCH_TEMPERATURE", "0")),
        "top_p": float(os.environ.get("BENCH_TOP_P", "1.0")),
        "top_k": int(os.environ.get("BENCH_TOP_K", "-1")),
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    t0 = time.perf_counter()
    ttft = None
    first = last = None
    chunks = 0
    usage = {}
    finish = None
    error = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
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
                choices = obj.get("choices") or []
                if choices:
                    ch = choices[0]
                    finish = ch.get("finish_reason") or finish
                    delta = ch.get("delta") or {}
                    if (
                        delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("reasoning")
                    ):
                        now = time.perf_counter()
                        if first is None:
                            first = now
                            ttft = now - t0
                        last = now
                        chunks += 1
        total = time.perf_counter() - t0
    except Exception as exc:
        total = time.perf_counter() - t0
        error = f"{type(exc).__name__}: {str(exc)[:500]}"
    ct = usage.get("completion_tokens")
    pt = usage.get("prompt_tokens")
    decode_tps = None
    wall_tps = None
    tpot_ms = None
    if not error and ct:
        wall_tps = ct / total
        if first is not None and ct > 1 and (last - first) > 0:
            decode_tps = (ct - 1) / (last - first)
            tpot_ms = (last - first) * 1000 / (ct - 1)
    return {
        "error": error,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "finish_reason": finish,
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "total_s": round(total, 3),
        "decode_token_s": round(decode_tps, 2) if decode_tps else None,
        "wall_token_s": round(wall_tps, 2) if wall_tps else None,
        "tpot_ms": round(tpot_ms, 1) if tpot_ms else None,
        "stream_chunks": chunks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-file", default="/root/.gk")
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--requests", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.key_file) as key_file:
        key = key_file.read().strip()
    n = a.requests or a.concurrency
    url = a.url.rstrip("/") + "/v1/chat/completions"
    before = metrics(a.url, a.model)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        futures = [pool.submit(one, url, a.model, key, a.max_tokens) for _ in range(n)]
        rows = [f.result() for f in futures]
    span = time.perf_counter() - t0
    after = metrics(a.url, a.model)
    delta = {k: after[k] - before[k] for k in before}
    good = [r for r in rows if not r["error"] and r["completion_tokens"]]
    result = {
        "concurrency": a.concurrency,
        "requests": n,
        "max_tokens": a.max_tokens,
        "temperature": float(os.environ.get("BENCH_TEMPERATURE", "0")),
        "top_p": float(os.environ.get("BENCH_TOP_P", "1.0")),
        "top_k": int(os.environ.get("BENCH_TOP_K", "-1")),
        "wall_seconds": round(span, 2),
        "rows": rows,
        "aggregate_completion_tokens_per_s": round(
            sum(r["completion_tokens"] for r in good) / span, 2
        )
        if good
        else None,
        "mean_decode_token_s": round(
            statistics.mean([r["decode_token_s"] for r in good if r["decode_token_s"]]),
            2,
        )
        if any(r["decode_token_s"] for r in good)
        else None,
        "mean_wall_token_s": round(
            statistics.mean([r["wall_token_s"] for r in good if r["wall_token_s"]]), 2
        )
        if good
        else None,
        "metrics_delta": delta,
    }
    if delta["drafts"]:
        result["accepted_tokens_per_draft_step"] = round(
            delta["accepted_tokens"] / delta["drafts"], 3
        )
        result["tokens_per_draft_step_incl_bonus"] = round(
            (delta["accepted_tokens"] + delta["drafts"]) / delta["drafts"], 3
        )
        result["acceptance_rate"] = (
            round(delta["accepted_tokens"] / delta["draft_tokens"], 3)
            if delta["draft_tokens"]
            else None
        )
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "concurrency",
                    "requests",
                    "wall_seconds",
                    "mean_decode_token_s",
                    "mean_wall_token_s",
                    "aggregate_completion_tokens_per_s",
                    "accepted_tokens_per_draft_step",
                    "tokens_per_draft_step_incl_bonus",
                    "acceptance_rate",
                    "metrics_delta",
                )
                if k in result
            },
            ensure_ascii=False,
        )
    )
    for i, r in enumerate(rows):
        print(i, json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
