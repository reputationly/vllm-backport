"""Decode-speed bench for speculative decoding A/B (c=1 or concurrent).

usage: decode_bench.py <base_url> <model> <out.jsonl> [concurrency] [prompt_tokens_pad]
Streams each request, fixed 512 output tokens (ignore_eos), temperature 0.
TPOT = (total - ttft) / (completion_tokens - 1) using usage.completion_tokens,
because a speculative step can put several tokens in one stream chunk.
"""
import json, sys, time, uuid, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE, MODEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CONC = int(sys.argv[4]) if len(sys.argv) > 4 else 1
PAD = int(sys.argv[5]) if len(sys.argv) > 5 else 0
PROMPTS = [
    ("code", "用 Python 写一个线程安全的 LRU 缓存类，支持 get/put/过期时间，并附带单元测试。"),
    ("essay", "写一篇约 800 字的文章，介绍长城的历史、建造方式以及它在今天的意义。"),
    ("math", "一个水池有进水管和出水管，进水管 6 小时注满，出水管 9 小时放空。两管同时开，多久注满？请逐步推理。"),
    ("json", "生成 10 条虚构的用户订单记录，JSON 数组格式，字段包含 id、user、items、total、created_at。"),
]
FILLER = ("The valley was quiet that morning, and the river ran slowly past the old mill. "
          "Shepherds walked their flocks along the ridge while the clouds gathered above. ")

def one(tag, text):
    content = text
    if PAD:
        content = f"[session {uuid.uuid4()}] " + FILLER * (PAD // 35) + "\n\n" + text
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 512,
            "temperature": 0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; out = ""; reasoning = ""; usage = None
    for line in urllib.request.urlopen(req, timeout=3600):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        d = json.loads(line[6:])
        if d.get("usage"):
            usage = d["usage"]
        for ch in d.get("choices") or []:
            dl = ch.get("delta") or {}
            piece = (dl.get("content") or "") + (dl.get("reasoning_content") or dl.get("reasoning") or "")
            if piece and ttft is None:
                ttft = time.time() - t0
            out += dl.get("content") or ""
            reasoning += dl.get("reasoning_content") or dl.get("reasoning") or ""
    total = time.time() - t0
    n = usage["completion_tokens"]
    return {"tag": tag, "conc": CONC, "pad": PAD, "prompt_tokens": usage["prompt_tokens"], "completion_tokens": n,
            "ttft_s": round(ttft, 3), "total_s": round(total, 3), "tpot_ms": round((total - ttft) / max(n - 1, 1) * 1000, 2),
            "out_tok_per_s": round(n / (total - ttft), 1), "text": reasoning + "\n<<CONTENT>>\n" + out}

with open(OUT, "a") as f:
    jobs = [p for p in PROMPTS for _ in range(max(1, CONC // len(PROMPTS)) if CONC > 1 else 1)]
    if CONC > 1:
        jobs = (PROMPTS * ((CONC + len(PROMPTS) - 1) // len(PROMPTS)))[:CONC]
    with ThreadPoolExecutor(CONC) as ex:
        for r in ex.map(lambda p: one(*p), jobs) if CONC > 1 else (one(*p) for p in jobs):
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            print(json.dumps({k: v for k, v in r.items() if k != "text"}), flush=True)
