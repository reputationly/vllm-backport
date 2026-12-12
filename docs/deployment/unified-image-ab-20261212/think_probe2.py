import json, sys, urllib.request
BASE, MODEL = sys.argv[1], sys.argv[2]
q = json.loads(open("gsm8k_test.jsonl").readline())["question"] + "\n\nSolve the problem step by step. End your reply with a final line of the form '#### <number>'."
for kw in ("both_off",):
    body = {"model": MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": 1024, "temperature": 0}
    body["chat_template_kwargs"] = {"thinking": False}; body["thinking"] = {"type": "disabled"}
    d = json.loads(urllib.request.urlopen(urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=600).read())
    m = d["choices"][0]["message"]; u = d["usage"]
    print(kw, "ctok", u["completion_tokens"], "reasoning_tokens", (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
          "reasoning_len", len(m.get("reasoning_content") or m.get("reasoning") or ""), "content_head", repr((m.get("content") or "")[:80]))
