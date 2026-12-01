"""Base-model-friendly harness: few-shot completions + stop sequences."""
import argparse, json
import requests

FEWSHOT = """Question: What is 12 * 12?
Answer: 144

Question: Name the capital of Italy.
Answer: Rome

Question: Translate "good morning" into Chinese.
Answer: 早上好

"""

STOP_STR = "\n\n"   # 该 fork 的 completions API 只接受单个字符串 stop

TASKS = [
    ("math", "What is 13 * 17?"),
    ("reason", "A train travels 60 km in 45 minutes. How far in 2 hours, in km?"),
    ("chinese", "请用一句话解释什么是光合作用。"),
    ("knowledge", "Name the capitals of France, Japan and Australia, comma separated."),
    ("code", "Write one line of Python that reverses a list named xs."),
]

def ask(base, model, q, max_tokens, stops=True, key=None):
    prompt = FEWSHOT + f"Question: {q}\nAnswer:"
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0}
    if stops:
        payload["stop"] = STOP_STR
    hdr = {"Authorization": f"Bearer {key}"} if key else {}
    r = requests.post(f"{base}/v1/completions", json=payload, headers=hdr, timeout=300)
    b = r.json()
    if "choices" not in b:
        return f"[ERROR] {str(b)[:150]}"
    return b["choices"][0].get("text", "")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:19040")
    ap.add_argument("--model", default="/models/Models/ERNIE-5.5-Flash-Base-BF16")
    ap.add_argument("--key")
    ap.add_argument("--max-tokens", type=int, default=96)
    a = ap.parse_args()
    for tag, q in TASKS:
        raw = ask(a.base, a.model, q, a.max_tokens, stops=False, key=a.key)
        cut = ask(a.base, a.model, q, a.max_tokens, stops=True, key=a.key)
        print(f"\n===== [{tag}] {q[:60]} =====")
        print(f"-- 无 stop（前 300 字）--\n{raw.strip()[:300] or '(empty)'}")
        print(f"-- 加 few-shot + stop --\n{cut.strip()[:300] or '(empty)'}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
