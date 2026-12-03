"""Streaming-path probes: leading newline, terminal finish_reason, answer budget."""
import json, sys, time, urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "qwen3.8-flash-fp8"
TOOLS = [{"type": "function",
          "function": {"name": "get_weather",
                       "parameters": {"type": "object",
                                      "properties": {"city": {"type": "string"}},
                                      "required": ["city"]}}}]

CASES = [
    # (tag, payload)
    ("think_default", {"messages": [{"role": "user", "content": "解释一下什么是前缀缓存，两句话。"}],
                       "max_tokens": 256}),
    ("no_think_effort_none", {"messages": [{"role": "user", "content": "只回答：OK"}],
                              "reasoning_effort": "none", "max_tokens": 32}),
    ("answer_budget_32", {"messages": [{"role": "user",
                                        "content": "先仔细思考，然后从 1 数到 200，用逗号分隔。"}],
                          "max_tokens": 32}),
    ("plain_short_budget", {"messages": [{"role": "user", "content": "从 1 数到 50，用逗号分隔。"}],
                            "max_tokens": 16}),
    ("tool_required_stream", {"messages": [{"role": "user", "content": "北京天气怎么样？用工具查。"}],
                              "tools": TOOLS, "tool_choice": "required", "max_tokens": 256}),
]

def stream(tag, payload):
    body = json.dumps({"model": MODEL, "stream": True,
                       "stream_options": {"include_usage": True}, **payload}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    rec = {"tag": tag, "ok": True, "content": "", "reasoning_len": 0,
           "first_content": None, "finish_reasons": [], "tool_calls": 0,
           "chunks": 0, "usage": None, "ttft_s": None}
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except Exception:
                    continue
                rec["chunks"] += 1
                if obj.get("usage"):
                    rec["usage"] = obj["usage"]
                for ch in obj.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        if rec["first_content"] is None:
                            rec["first_content"] = repr(d["content"][:12])
                            rec["ttft_s"] = round(time.time() - t0, 3)
                        rec["content"] += d["content"]
                    if d.get("reasoning_content"):
                        rec["reasoning_len"] += len(d["reasoning_content"])
                    if d.get("tool_calls"):
                        rec["tool_calls"] += len(d["tool_calls"])
                    if ch.get("finish_reason"):
                        rec["finish_reasons"].append(ch["finish_reason"])
        rec["total_s"] = round(time.time() - t0, 3)
        rec["content_head"] = repr(rec["content"][:24])
        rec["content_len"] = len(rec["content"])
        rec["starts_with_newline"] = rec["content"].startswith("\n")
    except Exception as e:
        rec.update(ok=False, err=f"{type(e).__name__}: {str(e)[:150]}")
    print(json.dumps(rec, ensure_ascii=False))
    return rec

out = [stream(tag, p) for tag, p in CASES]
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "/tmp/stream_baseline.json", "w"),
          ensure_ascii=False, indent=1)
