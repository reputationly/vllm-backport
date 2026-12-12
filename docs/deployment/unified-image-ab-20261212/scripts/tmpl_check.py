import json, sys, urllib.request
MODE = sys.argv[1]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "查询天气", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
CASES = [
    ("user", [{"role": "user", "content": "你好，介绍一下你自己。"}], None, {}),
    ("system", [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "1+1=?"}], None, {}),
    ("multiturn", [{"role": "user", "content": "北京在哪"}, {"role": "assistant", "content": "北京在中国北部。"}, {"role": "user", "content": "上海呢？"}], None, {}),
    ("tools", [{"role": "user", "content": "北京天气怎么样"}], TOOLS, {}),
    ("toolcall", [{"role": "user", "content": "北京天气怎么样"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"北京\"}"}}]}, {"role": "tool", "tool_call_id": "c1", "content": "晴，25度"}], TOOLS, {}),
    ("nothink", [{"role": "user", "content": "1+1=?"}], None, {"enable_thinking": False}),
    ("think", [{"role": "user", "content": "1+1=?"}], None, {"enable_thinking": True}),
]
out = {}
if MODE == "prod":
    base, model = sys.argv[2], sys.argv[3]
    for name, msgs, tools, kw in CASES:
        body = {"model": model, "messages": msgs, "add_generation_prompt": True}
        if tools: body["tools"] = tools
        if kw: body["chat_template_kwargs"] = kw
        d = json.loads(urllib.request.urlopen(urllib.request.Request(base + "/tokenize", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=60).read())
        out[name] = d["tokens"]
else:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sys.argv[2], trust_remote_code=True)
    tmpl = open(sys.argv[3]).read()
    import copy
    for name, msgs, tools, kw in CASES:
        msgs = copy.deepcopy(msgs)
        for m in msgs:
            for tc in m.get("tool_calls") or []:
                if isinstance(tc["function"]["arguments"], str):
                    tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
        text = tok.apply_chat_template(msgs, tools=tools, chat_template=tmpl, tokenize=False, add_generation_prompt=True, **kw)
        out[name] = tok.encode(text, add_special_tokens=False)
print(json.dumps(out))
