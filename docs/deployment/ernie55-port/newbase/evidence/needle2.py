import json, random, sys, time, urllib.request, uuid
LENS, BASE, MODEL, MODE = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
FILLER = ("The valley was quiet that morning, and the river ran slowly past the old mill. "
          "Shepherds walked their flocks along the ridge while the clouds gathered above. ")
NEEDLE = "The secret access code for the northern gate is {code}."
Q = "\nWhat is the secret access code for the northern gate? Answer with the code only."
def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())
def run(length, depth, seed):
    rng = random.Random(seed); code = f"AR-{rng.randint(100000, 999999)}"
    n = max(8, length // 35); parts = [FILLER] * n; parts[int(n * depth)] = NEEDLE.format(code=code) + " "
    prompt = f"[session {uuid.uuid4()}] " + "".join(parts) + Q
    t = time.time()
    try:
        if MODE == "chat":
            d = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                     "max_tokens": 512, "temperature": 0})
            m = d["choices"][0]["message"]; text = (m.get("content") or "") + " | " + (m.get("reasoning_content") or m.get("reasoning") or "")
        else:
            d = post("/v1/completions", {"model": MODEL, "prompt": prompt, "max_tokens": 96, "temperature": 0})
            text = d["choices"][0]["text"] or ""
    except Exception as e:
        return dict(length=length, depth=depth, ok=None, err=str(e)[:200])
    return dict(length=length, depth=depth, mode=MODE, ptok=d["usage"]["prompt_tokens"], ctok=d["usage"]["completion_tokens"],
                ok=code in text, secs=round(time.time() - t, 1), ans=text[:110].replace("\n", " "))
for L in map(int, LENS.split(",")):
    for i, dep in enumerate((0.1, 0.5, 0.9)):
        print(json.dumps(run(L, dep, L * 10 + i), ensure_ascii=False), flush=True)
