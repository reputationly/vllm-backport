#!/usr/bin/env python3
"""Calibrate and run cold-request TTFT measurements at several prompt lengths.

The generated prompts are deterministic from a salt. Prepare records calibrated
generator sizes so each TP/PP configuration receives exactly the same prompts.
"""

import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
import zlib

W = [
    "山川",
    "河海",
    "星辰",
    "雨雪",
    "风雷",
    "松柏",
    "梅兰",
    "竹菊",
    "楼台",
    "舟车",
    "灯火",
    "城郭",
    "田野",
    "稻麦",
    "蚕桑",
    "琴瑟",
    "钟鼓",
    "笔墨",
    "纸砚",
    "茶酒",
]
QUESTION = (
    "\n\n请用中文写一篇约1500字的分析文章，题目是《技术标准与创新的关系》，"
    "要求有引言、三个分论点、结论。不要复述原文。"
)
COUNTERS = (
    "prefix_cache_hits_total",
    "prefix_cache_queries_total",
    "external_prefix_cache_hits_total",
    "external_prefix_cache_queries_total",
)


def gen(units, salt):
    rng = random.Random(zlib.crc32(salt.encode()))
    out = []
    n = 0
    while n < units * 2:
        s = (
            " ".join(rng.choice(W) for _ in range(12))
            + f".{salt}-{rng.randint(0, 10**9)}\n"
        )
        out.append(s)
        n += len(s)
    return "".join(out)


def prompt_text(entry):
    return gen(entry["units"], entry["salt"]) + QUESTION


def request_json(url, payload, key, timeout=1800):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + key,
        },
    )
    return urllib.request.urlopen(req, timeout=timeout)


def tokenize(base, model, key, text):
    url = base.rstrip("/") + "/tokenize"
    try:
        r = request_json(url, {"model": model, "prompt": text}, key, timeout=600)
        with r:
            return json.loads(r.read())["count"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"tokenize failed: {e.read().decode()[:500]}") from e


def calibrate(base, model, key, target, salt):
    units = max(1, int(target / 1.64))
    raw = prompt_text({"units": units, "salt": salt})
    count = tokenize(base, model, key, raw)
    for _ in range(6):
        tolerance = max(8, target // 4096)
        if abs(count - target) <= tolerance:
            break
        units = max(1, round(units * target / count))
        raw = prompt_text({"units": units, "salt": salt})
        count = tokenize(base, model, key, raw)
    return {
        "target_tokens": target,
        "salt": salt,
        "units": units,
        "raw_tokens": count,
        "chars": len(raw),
    }


def counters(base):
    r = urllib.request.urlopen(base.rstrip("/") + "/metrics", timeout=30)
    with r:
        text = r.read().decode()
    out = {}
    for name in COUNTERS:
        pat = re.compile(
            r"^vllm:" + re.escape(name) + r"\{[^}]*\}\s+([0-9.eE+-]+)$", re.M
        )
        out[name] = sum(float(x) for x in pat.findall(text))
    return out


def run_one(base, model, key, entry, max_tokens):
    text = prompt_text(entry)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
    }
    before = counters(base)
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + key,
        },
    )
    t0 = time.perf_counter()
    ttft = None
    total = None
    usage = {}
    finish = None
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                for choice in obj.get("choices") or []:
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    if (
                        delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("reasoning")
                    ) and ttft is None:
                        ttft = time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        detail = e.read().decode()[:1000]
        raise RuntimeError(
            f"request for {entry['target_tokens']} failed: {detail}"
        ) from e
    total = time.perf_counter() - t0
    after = counters(base)
    delta = {k: after[k] - before[k] for k in COUNTERS}
    details = usage.get("prompt_tokens_details") or {}
    prompt_tokens = usage.get("prompt_tokens")
    result = {
        **entry,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": finish,
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "total_s": round(total, 3),
        "prompt_tokens_per_s_at_ttft": (
            round(prompt_tokens / ttft, 1) if ttft and prompt_tokens else None
        ),
        "cached_tokens": details.get("cached_tokens"),
        "cache_delta": delta,
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--key-file", default="/root/.gk")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--targets", default="")
    ap.add_argument("--salt-prefix", default="optv2-len")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    with open(args.key_file) as f:
        key = f.read().strip()
    if os.path.exists(args.plan) and not args.targets:
        with open(args.plan) as f:
            plan = json.load(f)
        entries = plan["entries"]
    else:
        if args.targets:
            targets = [int(x) for x in args.targets.split(",") if x]
            entries = [
                calibrate(
                    args.url,
                    args.model,
                    key,
                    target,
                    f"{args.salt_prefix}{target // 1024}k",
                )
                for target in targets
            ]
        else:
            raise SystemExit("provide --targets or an existing --plan")
        plan = {"entries": entries}
        with open(args.plan, "w") as f:
            json.dump(plan, f, ensure_ascii=False, indent=1)
        for entry in entries:
            print(json.dumps(entry, ensure_ascii=False))
    if not args.run:
        return
    results = []
    for entry in entries:
        result = run_one(args.url, args.model, key, entry, args.max_tokens)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"entries": results}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
