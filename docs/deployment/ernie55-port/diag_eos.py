import json
import requests
BASE = "http://127.0.0.1:19050"
MODEL = "/models/Models/ERNIE-5.5-Flash-Base-BF16"
p = {"model": MODEL, "messages": [{"role":"user","content":"Write a Python one-liner that reverses a list named xs."}],
     "max_tokens": 4, "temperature": 0.0, "logprobs": True, "top_logprobs": 3}
b = requests.post(f"{BASE}/v1/chat/completions", json=p, timeout=300).json()
c = b["choices"][0]
lp = (c.get("logprobs") or {}).get("content") or []
print("finish:", c.get("finish_reason"))
for t in lp[:3]:
    print("token:", repr(t.get("token")), "| top:", [(x["token"], round(x["logprob"],2)) for x in (t.get("top_logprobs") or [])][:3])
