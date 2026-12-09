import json, random, sys, time, urllib.request, uuid
K = open("/root/.gpustack_deploy_key").read().strip()
U = "http://10.0.0.203/v1/chat/completions"; M = "ernie55-sm80"
H = {"Content-Type": "application/json", "Authorization": "Bearer " + K}
def post(b):
    return json.loads(urllib.request.urlopen(urllib.request.Request(U, data=json.dumps(b).encode(), headers=H), timeout=1200).read())
m = post({"model": M, "messages": [{"role": "user", "content": "123 加 456 等于多少？只给数字。"}], "max_tokens": 600, "temperature": 0})["choices"][0]["message"]
print("basic: content=%r reasoning_content_len=%d has_reasoning_key=%s" % (m.get("content"), len(m.get("reasoning_content") or ""), "reasoning" in m))
tools = [{"type": "function", "function": {"name": "get_weather", "description": "查询城市天气",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
c = post({"model": M, "messages": [{"role": "user", "content": "北京今天天气怎么样？"}], "tools": tools, "tool_choice": "auto", "max_tokens": 800, "temperature": 0})["choices"][0]
print("tool:", c["finish_reason"], json.dumps(c["message"].get("tool_calls"), ensure_ascii=False)[:160])
r = urllib.request.Request(U, data=json.dumps({"model": M, "messages": [{"role": "user", "content": "用一句话介绍长城"}], "max_tokens": 400, "temperature": 0, "stream": True}).encode(), headers=H)
cc = rc = 0; txt = ""
for line in urllib.request.urlopen(r, timeout=600):
    line = line.decode().strip()
    if not line.startswith("data: ") or line == "data: [DONE]": continue
    ch = json.loads(line[6:]).get("choices") or []
    if not ch: continue
    d = ch[0].get("delta") or {}
    if d.get("content"): cc += 1; txt += d["content"]
    if d.get("reasoning_content"): rc += 1
print("stream: content_chunks=%d reasoning_content_chunks=%d | %s" % (cc, rc, txt[:60]))
FILLER = ("The valley was quiet that morning, and the river ran slowly past the old mill. "
          "Shepherds walked their flocks along the ridge while the clouds gathered above. ")
ok = n = 0
for L in (8000, 32000, 62000):
    for j, dep in enumerate((0.1, 0.5, 0.9)):
        code = f"AR-{random.Random(L * 7 + j).randint(100000, 999999)}"
        k = L // 35; parts = [FILLER] * k; parts[int(k * dep)] = f"The secret access code for the northern gate is {code}. "
        p = f"[session {uuid.uuid4()}] " + "".join(parts) + "\nWhat is the secret access code for the northern gate? Answer with the code only."
        t = time.time(); d = post({"model": M, "messages": [{"role": "user", "content": p}], "max_tokens": 512, "temperature": 0})
        msg = d["choices"][0]["message"]; hit = code in (msg.get("content") or "")
        ok += hit; n += 1
        print("needle", d["usage"]["prompt_tokens"], dep, hit, "%.1fs" % (time.time() - t))
print("needle pass %d/%d (code found in content)" % (ok, n))
