#!/usr/bin/env python3
"""Run the fixed tool-calling cases against one OpenAI-compatible endpoint."""
import argparse, concurrent.futures, json, os, time, urllib.request


def normstr(x):
    return "".join(str(x).lower().split())


def matches(candidate, value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return float(candidate) == float(value)
        except (TypeError, ValueError):
            return False
    return normstr(candidate) in {normstr(x) for x in (value if isinstance(value, list) else [value])}


def run_one(item, base_url, key, model, thinking, max_tokens, timeout):
    body = {"model": model, "messages": item["messages"], "tools": item["tools"],
            "tool_choice": item.get("tool_choice", "auto"), "temperature": 0,
            "max_tokens": max_tokens}
    if thinking is not None:
        body["enable_thinking"] = thinking
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    t0 = time.perf_counter(); error = None; data = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
    except Exception as e:
        error = f"{type(e).__name__}: {str(e)[:500]}"
    dt = round(time.perf_counter() - t0, 3)
    if error:
        return {"id": item["id"], "error": error, "latency_s": dt}
    ch = data["choices"][0]; msg = ch.get("message") or {}
    calls = []
    for c in msg.get("tool_calls") or []:
        fn = c.get("function") or c
        arg = fn.get("arguments")
        try:
            arg = json.loads(arg) if isinstance(arg, str) else (arg or {})
        except Exception:
            arg = {"_raw": arg}
        calls.append({"name": fn.get("name"), "arguments": arg})
    expected = item["expected"]
    names = [c["name"] for c in calls]
    name_ok = expected["name"] in names
    args_ok = False
    if name_ok:
        actual = next(c["arguments"] for c in calls if c["name"] == expected["name"])
        args_ok = isinstance(actual, dict) and all(matches(actual.get(k), v) for k, v in expected["args"].items())
    return {"id": item["id"], "error": None, "tool_calls": calls,
            "name_used": expected["name"] in names, "args_ok": args_ok,
            "passed": name_ok and args_ok, "finish_reason": ch.get("finish_reason"),
            "content": msg.get("content") or "", "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
            "usage": data.get("usage") or {}, "latency_s": dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default="http://10.0.0.203/v1")
    ap.add_argument("--model", default="ling-3.3-flash")
    ap.add_argument("--api-key-file", default="/root/.gk")
    ap.add_argument("--thinking", choices=["on", "off", "default"], default="off")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=2); ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args()
    key = os.environ.get("EVAL_API_KEY") or open(a.api_key_file).read().strip()
    items = [json.loads(l) for l in open(a.input) if l.strip()]
    thinking = {"on": True, "off": False, "default": None}[a.thinking]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        fs = [pool.submit(run_one, x, a.base_url, key, a.model, thinking, a.max_tokens, a.timeout) for x in items]
        rows = [f.result() for f in fs]
    order = {x["id"]: i for i, x in enumerate(items)}
    rows.sort(key=lambda r: order[r["id"]])
    with open(a.output, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"n": len(rows), "passed": sum(bool(r.get("passed")) for r in rows),
                      "errors": sum(r.get("error") is not None for r in rows),
                      "name_used": sum(bool(r.get("name_used")) for r in rows), "output": a.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
