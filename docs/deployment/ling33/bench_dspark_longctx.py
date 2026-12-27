#!/usr/bin/env python3
"""Run a ~1M-token prompt that asks for a long answer; report TTF and acceptance."""
import argparse, json, os, random, time, urllib.request, zlib
from bench_dspark_speed import metrics

W = "山川 河海 星辰 雨雪 风雷 松柏 梅兰 竹菊 楼台 舟车 灯火 城郭 田野 稻麦 蚕桑 琴瑟 钟鼓 笔墨 纸砚 茶酒".split()


def gen(units, salt):
    r = random.Random(zlib.crc32(salt.encode())); out = []; n = 0
    while n < units * 2:
        s = " ".join(r.choice(W) for _ in range(12)) + f".{salt}-{r.randint(0, 10**9)}\n"
        out.append(s); n += len(s)
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)  # e.g. http://HOST:PORT
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-file", default="/root/.gk")
    ap.add_argument("--target-tokens", type=int, default=1040000)
    ap.add_argument("--salt", required=True)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    key = open(a.key_file).read().strip()
    text = gen(int(a.target_tokens / 1.64), a.salt)
    question = "\n\n最后请用中文写一篇约1500字的分析文章，题目是《技术标准与创新的关系》，要求有引言、三个分论点、结论。不要复述原文。"
    payload = {"model": a.model, "messages": [{"role": "user", "content": text + question}],
               "max_tokens": a.max_tokens, "temperature": 0, "stream": True,
               "stream_options": {"include_usage": True}, "enable_thinking": False}
    req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    before = metrics(a.url, a.model)
    t0 = time.perf_counter(); ttft = None; first = last = None; chunks = 0; usage = {}; finish = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            data = line[5:].strip()
            if data == "[DONE]": break
            try: obj = json.loads(data)
            except Exception: continue
            if obj.get("usage"): usage = obj["usage"]
            for ch in obj.get("choices") or []:
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter(); first = first or now; last = now; ttft = ttft or now - t0; chunks += 1
    total = time.perf_counter() - t0
    after = metrics(a.url, a.model); delta = {k: after[k] - before[k] for k in before}
    ct = usage.get("completion_tokens") or chunks
    result = {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": ct,
              "finish_reason": finish, "ttft_s": round(ttft, 2) if ttft else None,
              "total_s": round(total, 2), "accepted_tokens_per_draft": delta["accepted_tokens"] / delta["drafts"] if delta["drafts"] else None,
              "tokens_per_draft_step_incl_bonus": (delta["accepted_tokens"] + delta["drafts"]) / delta["drafts"] if delta["drafts"] else None,
              "metrics_delta": delta}
    with open(a.out, "w") as f: json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
