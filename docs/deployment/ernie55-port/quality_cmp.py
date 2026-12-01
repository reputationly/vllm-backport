"""Same prompts to two endpoints; print outputs for side-by-side quality judgement."""
import argparse, json, sys
import requests

PROMPTS = [
    ("fact",      "The capital of France is Paris. The capital of Japan is"),
    ("math",      "Compute 13 * 17. Show the result only: 13 * 17 ="),
    ("reason",    "A train travels 60 km in 45 minutes. At the same speed, how far does it travel in 2 hours? Answer with the number of km."),
    ("chinese",   "请用一句话解释什么是光合作用。"),
    ("code",      "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
    ("instruct",  "List exactly three primary colors, one per line, and nothing else."),
]

def call(base, model, prompt, max_tokens, key=None):
    hdr = {"Authorization": f"Bearer {key}"} if key else {}
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0}
    r = requests.post(f"{base}/v1/completions", json=payload, headers=hdr, timeout=600)
    body = r.json()
    if "choices" not in body:
        return f"[ERROR] {str(body)[:160]}"
    return body["choices"][0].get("text", "")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-base", required=True); ap.add_argument("--a-model", required=True)
    ap.add_argument("--a-key", default=None)
    ap.add_argument("--b-base", required=True); ap.add_argument("--b-model", required=True)
    ap.add_argument("--b-key", default=None)
    ap.add_argument("--max-tokens", type=int, default=96)
    a = ap.parse_args()
    for tag, p in PROMPTS:
        ta = call(a.a_base, a.a_model, p, a.max_tokens, a.a_key)
        tb = call(a.b_base, a.b_model, p, a.max_tokens, a.b_key)
        print(f"\n===== [{tag}] =====")
        print(f"--- A ({a.a_model}) ---")
        print(ta.strip()[:600] or "(empty)")
        print(f"--- B ({a.b_model}) ---")
        print(tb.strip()[:600] or "(empty)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
