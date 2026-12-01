"""Test ERNIE with the OFFICIAL chat template: single-turn, multi-turn, thinking."""
import json
import requests

BASE = "http://127.0.0.1:19050"
MODEL = "/models/Models/ERNIE-5.5-Flash-Base-BF16"

def chat(msgs, max_tokens=200, thinking=False):
    payload = {"model": MODEL, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0}
    if thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    r = requests.post(f"{BASE}/v1/chat/completions", json=payload, timeout=600)
    b = r.json()
    if "choices" not in b:
        return "[ERR] " + str(b)[:180]
    m = b["choices"][0]["message"]
    return (m.get("content") or "") + (("\n[reasoning] " + (m.get("reasoning_content") or "")) if m.get("reasoning_content") else "")

TASKS = [
    "What is 13 * 17? Reply with just the number.",
    "A train travels 60 km in 45 minutes. How far in 2 hours? One short sentence.",
    "请用一句话解释什么是光合作用。",
    "Write a Python one-liner that reverses a list named xs.",
    "Name the capitals of France, Japan and Australia, one line each.",
]

print("========== 单轮（官方模板） ==========")
for q in TASKS:
    print(f"\n>>> {q}\n{chat([{'role':'user','content':q}]).strip()[:400]}")

print("\n========== 多轮 ==========")
msgs = [{"role": "user", "content": "My favourite number is 7."},
        {"role": "assistant", "content": "Got it — 7 is your favourite number."},
        {"role": "user", "content": "Multiply it by 6 and tell me the result."}]
print(chat(msgs).strip()[:400])

print("\n========== 开启 thinking ==========")
print(chat([{"role": "user", "content": "What is 17 * 23? Think step by step."}], thinking=True).strip()[:600])
