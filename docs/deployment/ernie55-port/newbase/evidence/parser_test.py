import json, urllib.request
U = "http://10.0.0.229:19860/v1/chat/completions"
def post(b):
    r = urllib.request.Request(U, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())
for q in ["123 加 456 等于多少？只给数字。", "如果今天是星期三，三天后是星期几？"]:
    m = post({"model": "ernie55", "messages": [{"role": "user", "content": q}], "max_tokens": 600, "temperature": 0})["choices"][0]["message"]
    print("Q:", q, "| content:", repr((m.get("content") or "")[:80]), "| reasoning chars:", len(m.get("reasoning_content") or m.get("reasoning") or ""))
tools = [{"type": "function", "function": {"name": "get_weather", "description": "查询城市天气",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
d = post({"model": "ernie55", "messages": [{"role": "user", "content": "北京今天天气怎么样？"}], "tools": tools,
          "tool_choice": "auto", "max_tokens": 800, "temperature": 0})["choices"][0]
print("tool finish:", d["finish_reason"], "| tool_calls:", json.dumps(d["message"].get("tool_calls"), ensure_ascii=False)[:200])
# streaming
r = urllib.request.Request(U, data=json.dumps({"model": "ernie55", "messages": [{"role": "user", "content": "用一句话介绍长城"}],
    "max_tokens": 400, "temperature": 0, "stream": True}).encode(), headers={"Content-Type": "application/json"})
c = rc = 0; txt = ""
for line in urllib.request.urlopen(r, timeout=600):
    line = line.decode().strip()
    if not line.startswith("data: ") or line == "data: [DONE]": continue
    dl = json.loads(line[6:])["choices"][0]["delta"]
    if dl.get("content"): c += 1; txt += dl["content"]
    if dl.get("reasoning_content") or dl.get("reasoning"): rc += 1
print("stream content chunks:", c, "reasoning chunks:", rc, "| content:", txt[:80])
