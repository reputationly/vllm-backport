"""Two-hour soak for the ERNIE-5.5 A100 deployment.

Every ``--interval`` seconds it sends a short request; every 10 minutes a long
(32K) one. Any failure or restart is recorded, so the soak answers "does it stay
up and stay fast", not just "does one request work".
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
import urllib.error
import urllib.request
import uuid

FILLER = ("The valley was quiet that morning, and the river ran slowly past the old mill. "
          "Shepherds walked their flocks along the ridge while the clouds gathered above. ")


def one(ip: str, port: int, prompt_tokens: int, out_tokens: int = 64) -> dict:
    prompt = f"[{uuid.uuid4()}] " + FILLER * max(1, prompt_tokens // 35)
    body = json.dumps({
        "model": "ernie55", "prompt": prompt, "max_tokens": out_tokens,
        "temperature": 0, "stream": True,
    }).encode()
    req = urllib.request.Request(
        f"http://{ip}:{port}/v1/completions", data=body,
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
            if not json.loads(line[5:].strip())["choices"][0].get("text"):
                continue
            now = time.perf_counter()
            if ttft is None:
                ttft = now - t0
            times.append(now)
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {
        "ttft": ttft,
        "tpot": statistics.mean(gaps) if gaps else None,
        "tokens": len(times),
    }


def gpu_mem(node: str) -> str:
    # Runs on the node itself: an `ssh <self>` here would block on host-key or
    # network policy and stall the whole loop (it did, on the first attempt).
    cmd = ("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"
           if not node or node in ("localhost", "self")
           else f"ssh -o BatchMode=yes {node} nvidia-smi --query-gpu=memory.used "
                "--format=csv,noheader,nounits")
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
    return out.strip().replace("\n", "/")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="10.0.0.229")
    ap.add_argument("--port", type=int, default=19860)
    ap.add_argument("--node", default="llm21")
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--out", default="/root/soak.jsonl")
    args = ap.parse_args()

    end = time.time() + args.hours * 3600
    fh = open(args.out, "w")
    ok = fail = 0
    long_every = 600
    next_long = time.time() + long_every
    print(f"soak start: {args.hours}h, interval {args.interval}s, out {args.out}", flush=True)
    while time.time() < end:
        long = time.time() >= next_long
        if long:
            next_long = time.time() + long_every
        pt = 32768 if long else 2048
        rec = {"ts": round(time.time(), 1), "kind": "long" if long else "short", "prompt": pt}
        try:
            m = one(args.ip, args.port, pt)
            rec.update(m)
            ok += 1
        except Exception as exc:  # noqa: BLE001 - soak must survive
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
            fail += 1
        rec["gpu"] = gpu_mem(args.node)
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        status = "ok" if "error" not in rec else rec["error"]
        print(f"{rec['kind']:5s} ok={ok} fail={fail} {status}", flush=True)
        time.sleep(max(1, args.interval))
    fh.close()
    print(f"soak done: ok={ok} fail={fail}", flush=True)


if __name__ == "__main__":
    main()
