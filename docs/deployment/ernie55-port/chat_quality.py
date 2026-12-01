"""Fair quality comparison via /v1/chat/completions (chat template applied)."""
import argparse
import requests

TASKS = [
    ("math",     "What is 13 * 17? Reply with just the number."),
    ("reason",   "A train travels 60 km in 45 minutes. At the same speed, how far in 2 hours? Give the number of km and one short sentence of reasoning."),
    ("chinese",  "请用一句话解释什么是光合作用。"),
    ("code",     "Write a Python function that returns the n-th Fibonacci number. Output only the code."),
    ("knowledge","Name the capital cities of France, Japan and Australia. One line each."),
]

def chat(base, model, text, max_tokens, key=None):
    hdr = {"Authorization": f"Bearer {key}"} if key else {}
    payload = {"model": model, "messages": [{"role": "user", "content": text}],
               "max_tokens": max_tokens, "temperature": 0.0}
    try:
        r = requests.post(f"{base}/v1/chat/completions", json=payload, headers=hdr, timeout=600)
        b = r.json()
        if "choices" not in b:
            return f"[ERROR] {str(b)[:200]}"
        return b["choices"][0]["message"].get("content") or "(empty)"
    except Exception as e:  # noqa: BLE001
        return f"[EXC] {type(e).__name__}: {str(e)[:120]}"

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-base", required=True); ap.add_argument("--a-model", required=True); ap.add_argument("--a-key")
    ap.add_argument("--b-base", required=True); ap.add_argument("--b-model", required=True); ap.add_argument("--b-key")
    ap.add_argument("--max-tokens", type=int, default=160)
    a = ap.parse_args()
    for tag, q in TASKS:
        print(f"\n===== [{tag}] {q[:70]}... =====")
        print(f"--- A ({a.a_model}) ---\n{chat(a.a_base, a.a_model, q, a.max_tokens, a.a_key).strip()[:700]}")
        print(f"--- B ({a.b_model.split('/')[-1]}) ---\n{chat(a.b_base, a.b_model, q, a.max_tokens, a.b_key).strip()[:700]}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
