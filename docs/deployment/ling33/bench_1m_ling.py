# bench_1m.py - single-stream cold long-context benchmark: measures TTF, total time, TPOT, prefill tok/s.
# Usage: URL=http://<endpoint>/v1/chat/completions MODEL=<model> TARGET_TOKENS=900000 SALT=<unique> python3 bench_1m.py
"""Single-stream cold 1M-token request: TTF, total, TPOT."""
import json, os, random, sys, time, urllib.request, zlib

URL = os.environ.get("URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL = os.environ.get("MODEL", "deepseek-v4-1-flash")
TARGET = int(os.environ.get("TARGET_TOKENS", "1030000"))
SALT = os.environ.get("SALT", "cold1M")
W = ("山川 河海 星辰 雨雪 风雷 松柏 梅兰 竹菊 楼台 舟车 灯火 城郭 田野 稻麦 "
     "蚕桑 琴瑟 钟鼓 笔墨 纸砚 茶酒").split()

def gen(n_units, salt):
    r = random.Random(zlib.crc32(salt.encode()))
    parts, total = [], 0
    while total < n_units * 2:
        s = " ".join(r.choice(W) for _ in range(12)) + f"。{salt}一{r.randint(0, 10**9)}\n"
        parts.append(s)
        total += len(s)
    return "".join(parts)

prompt = gen(int(TARGET / 1.64), SALT)
print(f"prompt chars: {len(prompt)}", flush=True)
payload = {
    "model": MODEL,
    "messages": [{"role": "user", "content": prompt + "\n用一句话总结上文。"}],
    "max_tokens": int(os.environ.get("MAX_TOKENS", "32")),
    "temperature": 0,
    "stream": True,
    "stream_options": {"include_usage": True},
    "chat_template_kwargs": {"enable_thinking": False},
}
req = urllib.request.Request(
    URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
)
t0 = time.perf_counter()
ttf = None
chunks = 0
usage = {}
with urllib.request.urlopen(req, timeout=7200) as r:
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        choice = (obj.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
            chunks += 1
            if ttf is None:
                ttf = time.perf_counter() - t0
total = time.perf_counter() - t0
pt = usage.get("prompt_tokens")
ct = usage.get("completion_tokens") or chunks
tpot = (total - (ttf or 0)) / max(1, ct - 1) if ct and ttf else None
print(json.dumps({
    "prompt_tokens": pt,
    "completion_tokens": ct,
    "ttf_s": round(ttf, 2) if ttf else None,
    "total_s": round(total, 2),
    "tpot_ms": round(tpot * 1000, 1) if tpot else None,
    "prefill_tps": round(pt / ttf, 1) if (pt and ttf) else None,
}, ensure_ascii=False))
