"""采集固定 prompt 的 top-k logprobs，用于不同配比/精度之间的对拍。"""

import argparse
import json

import requests

PROMPTS = [
    "The capital of France is",
    "def fib(n):",
    "2026 年诺贝尔物理学奖授予",
    "SELECT name, COUNT(*) FROM users GROUP BY name HAVING",
    "The derivative of x^3 is",
    "Explain in one sentence why the sky is blue:",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18160")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for p in PROMPTS:
        r = requests.post(
            f"{args.base}/v1/completions",
            json={
                "model": args.model,
                "prompt": p,
                "max_tokens": 8,
                "temperature": 0,
                "logprobs": 5,
                "echo": False,
            },
            timeout=120,
        )
        r.raise_for_status()
        ch = r.json()["choices"][0]
        rows.append(
            {
                "prompt": p,
                "text": ch.get("text"),
                "tokens": ch.get("logprobs", {}).get("tokens"),
                "top_logprobs": ch.get("logprobs", {}).get("top_logprobs"),
            }
        )
        print(f"ok: {p[:40]!r} -> {ch.get('text','')[:40]!r}")
    json.dump(rows, open(args.out, "w"), ensure_ascii=False, indent=1)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
