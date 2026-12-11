import json, random, sys, time, urllib.request, uuid
BASE, MODEL = sys.argv[1], sys.argv[2]; LENS = [int(x) for x in sys.argv[3].split(",")]
FILLER = ("The valley was quiet that morning, and the river ran slowly past the old mill. "
          "Shepherds walked their flocks along the ridge while the clouds gathered above. ")
for L in LENS:
    code = f"AR-{random.Random(L).randint(100000, 999999)}"
    k = L // 35; parts = [FILLER] * k; parts[k // 2] = f"The secret access code for the northern gate is {code}. "
    p = f"[session {uuid.uuid4()}] " + "".join(parts) + "\nWhat is the secret access code for the northern gate? Answer with the code only."
    body = {"model": MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": 256, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; text = ""; ptok = None; n = 0
    try:
        for line in urllib.request.urlopen(req, timeout=7200):
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            d = json.loads(line[6:])
            if d.get("usage"): ptok = d["usage"]["prompt_tokens"]
            for ch in d.get("choices") or []:
                dl = ch.get("delta") or {}
                piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                if piece:
                    n += 1
                    if ttft is None: ttft = time.time() - t0
                    text += dl.get("content") or ""
        total = time.time() - t0
        tpot = (total - ttft) / max(n - 1, 1) * 1000 if ttft else None
        print(json.dumps({"target": L, "prompt_tokens": ptok, "ttft_s": round(ttft, 2) if ttft else None,
                          "prefill_tok_per_s": round(ptok / ttft) if ttft and ptok else None,
                          "tpot_ms": round(tpot, 1) if tpot else None, "needle_ok": code in text, "answer": text[-40:]}), flush=True)
    except Exception as e:
        print(json.dumps({"target": L, "error": str(e)[:300]}), flush=True)
