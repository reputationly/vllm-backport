"""快速 6 题冒烟：判断输出是否退化。"""
import json, urllib.request
BASE = "http://127.0.0.1:19550"; MODEL = "ernie55-w4"
def ask(q, n=64):
    p = {"model": MODEL, "messages": [{"role": "user", "content": q}],
         "max_tokens": n, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(p).encode(),
                                 headers={"Content-Type": "application/json"})
    b = json.loads(urllib.request.urlopen(req, timeout=300).read())
    return (b["choices"][0]["message"].get("content") or "").strip()
for q in ["What is 13 * 17? Number only.", "Capital of Japan? One word.",
          "中国的首都是哪里？只回答城市名。", "What is 2+2? Number only."]:
    try:
        print(f"{q[:32]:34s} -> {ask(q)[:60]!r}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"{q[:32]:34s} -> ERR {type(e).__name__}: {str(e)[:80]}", flush=True)
