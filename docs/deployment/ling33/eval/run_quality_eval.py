#!/usr/bin/env python3
"""Run the fixed GSM8K/IFEval sets against one OpenAI-compatible endpoint.

Responses are written as JSONL and scored later (IFEval uses the public
instruction_following_eval checker).  No third-party library is required here.
"""
import argparse
import concurrent.futures
import json
import os
import re
import time
import urllib.error
import urllib.request

GSM_SYSTEM = (
    "Solve the problem. Give your final numeric answer after the marker "
    "'####', with no other text after it."
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_number(text):
    if not text:
        return None
    text = text.replace(",", "")
    hits = re.findall(r"-?\d+(?:\.\d+)?", text)
    if not hits:
        return None
    value = hits[-1]
    return value.rstrip("0").rstrip(".") if "." in value else value


def build_messages(dataset, item):
    if dataset == "gsm8k":
        content = "Question: " + item["question"] + "\nSolve it. Put the final numeric answer after '####'."
        return [{"role": "system", "content": GSM_SYSTEM}, {"role": "user", "content": content}]
    return [{"role": "user", "content": item["prompt"]}]


def post_json(url, key, body, timeout):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_one(dataset, item, base_url, key, model, thinking, max_tokens, timeout, retries):
    body = {
        "model": model,
        "messages": build_messages(dataset, item),
        "max_tokens": max_tokens,
        "temperature": float(os.environ.get("QUALITY_TEMPERATURE", "0")),
        "top_p": float(os.environ.get("QUALITY_TOP_P", "1.0")),
        "top_k": int(os.environ.get("QUALITY_TOP_K", "-1")),
    }
    if thinking is not None:
        body["enable_thinking"] = thinking
    url = base_url.rstrip("/") + "/chat/completions"
    last = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            data = post_json(url, key, body, timeout)
            dt = time.perf_counter() - t0
            ch = data["choices"][0]
            msg = ch.get("message") or {}
            return {
                "id": item.get("id", item.get("key")),
                "dataset": dataset,
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                "finish_reason": ch.get("finish_reason"),
                "usage": data.get("usage") or {},
                "latency_s": round(dt, 3),
                "error": None,
            }
        except Exception as exc:  # Keep the raw error for a reproducible failure.
            last = f"{type(exc).__name__}: {str(exc)[:500]}"
            time.sleep(min(2 ** attempt, 8))
    return {
        "id": item.get("id", item.get("key")),
        "dataset": dataset,
        "content": "",
        "reasoning": "",
        "finish_reason": None,
        "usage": {},
        "latency_s": None,
        "error": last,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "ifeval"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default="http://10.0.0.203/v1")
    ap.add_argument("--model", default="ling-3.3-flash")
    ap.add_argument("--api-key-file", default="/root/.gk")
    ap.add_argument("--thinking", choices=["on", "off", "default"], default="off")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    key = os.environ.get("EVAL_API_KEY") or open(args.api_key_file).read().strip()
    items = load_jsonl(args.input)
    if args.limit:
        items = items[: args.limit]
    thinking = {"on": True, "off": False, "default": None}[args.thinking]
    max_tokens = args.max_tokens or (1024 if args.dataset == "gsm8k" else 2048)

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [
            pool.submit(
                run_one,
                args.dataset,
                item,
                args.base_url,
                key,
                args.model,
                thinking,
                max_tokens,
                args.timeout,
                args.retries,
            )
            for item in items
        ]
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            if args.dataset == "gsm8k":
                item = next(x for x in items if x["id"] == row["id"])
                row["gold"] = item.get("gold")
                row["prediction"] = extract_number(row["content"])
            rows.append(row)
        # Matching is small (<=100) and order is helpful for review.
    order = {item.get("id", item.get("key")): i for i, item in enumerate(items)}
    rows.sort(key=lambda r: order[r["id"]])
    with open(args.output, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.dataset == "gsm8k":
        ok = sum(1 for r in rows if r.get("prediction") is not None and r.get("gold") is not None and extract_number(r["prediction"]) == extract_number(r["gold"]))
        print(json.dumps({"dataset": args.dataset, "n": len(rows), "correct": ok,
                          "accuracy": ok / len(rows) if rows else None,
                          "errors": sum(1 for r in rows if r.get("error")),
                          "thinking": args.thinking, "output": args.output}, ensure_ascii=False))
    else:
        print(json.dumps({"dataset": args.dataset, "n": len(rows),
                          "errors": sum(1 for r in rows if r.get("error")),
                          "thinking": args.thinking, "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
