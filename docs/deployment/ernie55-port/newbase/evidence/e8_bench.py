"""E8: TTFT / TPOT for the ERNIE-5.5 A100 deployment.

Streams a completion and records time-to-first-token and per-output-token time.
Usage: python3 e8_bench.py <port> [--concurrency N]
"""

from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.request

HOST = "10.0.0.229"


def one_request(port: int, prompt_tokens: int, out_tokens: int = 64) -> tuple[float, float]:
    # A repeated sentence gives a predictable token count; the exact count does
    # not matter for TTFT/TPOT, only that the prompt is long enough.
    word = "The quick brown fox jumps over the lazy dog. "
    prompt = word * max(1, prompt_tokens // 9)
    body = json.dumps(
        {
            "model": "ernie55",
            "prompt": prompt,
            "max_tokens": out_tokens,
            "temperature": 0,
            "stream": True,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://{HOST}:{port}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    times: list[float] = []
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            payload = json.loads(line[5:].strip())
            text = payload["choices"][0].get("text", "")
            if not text:
                continue
            now = time.perf_counter()
            if ttft is None:
                ttft = now - t0
            times.append(now)
    if ttft is None or len(times) < 2:
        raise RuntimeError("no streamed tokens")
    gaps = [b - a for a, b in zip(times, times[1:])]
    return ttft, statistics.mean(gaps)


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 19860
    for prompt_tokens in (2048, 32768, 60000):  # 64K cap on this deployment
        try:
            ttft, tpot = one_request(port, prompt_tokens)
            print(
                f"prompt~{prompt_tokens:6d} tok  TTFT={ttft:8.3f}s  TPOT={tpot * 1000:7.1f}ms",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"prompt~{prompt_tokens:6d} tok  FAILED {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
