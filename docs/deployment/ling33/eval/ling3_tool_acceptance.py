#!/usr/bin/env python3
"""Ling3 forced-tool acceptance: required/named/parallel x thinking off/on.

Each combination has its own 40 deterministic requests.  A success means the
OpenAI response contains the expected tool call(s), valid JSON arguments and
the requested values.  The tools deliberately have no "strict": true so the
Ling3 newline grammar is exercised.  No third-party dependencies.
"""
import argparse
import concurrent.futures
import json
import time
import urllib.error
import urllib.request

CITIES = [
    "Paris", "London", "Berlin", "Madrid", "Rome", "Lisbon", "Vienna", "Prague",
    "Warsaw", "Athens", "Dublin", "Oslo", "Stockholm", "Helsinki", "Copenhagen",
    "Amsterdam", "Brussels", "Zurich", "Geneva", "Budapest", "Bucharest", "Sofia",
    "Zagreb", "Ljubljana", "Bratislava", "Tallinn", "Riga", "Vilnius", "Reykjavik",
    "Luxembourg", "New York", "Chicago", "Boston", "Seattle", "Denver", "Miami",
    "Dallas", "Phoenix", "Toronto", "Vancouver",
]
UNITS = ["celsius", "fahrenheit"]
TIMES = ["12h", "24h"]


def tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for one city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": UNITS},
                    },
                    "required": ["city", "unit"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get the current local time for one city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "format": {"type": "string", "enum": TIMES},
                    },
                    "required": ["city", "format"],
                    "additionalProperties": False,
                },
            },
        },
    ]


def case(mode, index):
    city = CITIES[index]
    unit = UNITS[index % 2]
    fmt = TIMES[(index // 2) % 2]
    if mode == "parallel":
        prompt = (
            f"Use both get_weather and get_time in the same response for {city}: "
            f"call get_weather with unit {unit}, and call get_time with format {fmt}. "
            "Do not answer from memory; make both tool calls."
        )
    else:
        prompt = (
            f"Call get_weather for {city} with unit {unit}. "
            "Do not answer from memory; use the tool."
        )
    return {"city": city, "unit": unit, "format": fmt, "prompt": prompt}


def expected_calls(mode, c):
    weather = {"name": "get_weather", "args": {"city": c["city"], "unit": c["unit"]}}
    if mode == "parallel":
        time_call = {
            "name": "get_time",
            "args": {"city": c["city"], "format": c["format"]},
        }
        return [weather, time_call]
    return [weather]


def is_success(data, mode, c):
    try:
        msg = data["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        got = []
        for call in calls:
            fn = call.get("function", {})
            args = json.loads(fn.get("arguments", "null"))
            got.append({"name": fn.get("name"), "args": args})
        want = expected_calls(mode, c)
        if mode != "parallel" and len(got) != 1:
            return False, f"tool_calls={len(got)}", got
        return got == want, "ok" if got == want else "mismatch", got
    except Exception as exc:  # malformed arguments or response stay a failure
        return False, f"parse:{type(exc).__name__}:{exc}", None


def one(base_url, key, model, mode, thinking, index, max_tokens, timeout):
    c = case(mode, index)
    tool_choice = (
        {"type": "function", "function": {"name": "get_weather"}}
        if mode == "named"
        else "required"
    )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": c["prompt"]}],
        "tools": tools(),
        "tool_choice": tool_choice,
        "parallel_tool_calls": mode == "parallel",
        "max_tokens": max_tokens,
        "temperature": 0,
        "enable_thinking": thinking,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
        ok, why, got = is_success(data, mode, c)
        finish = data["choices"][0].get("finish_reason")
        return {
            "index": index, "ok": ok, "why": why, "got": got, "finish_reason": finish,
            "seconds": round(time.perf_counter() - t0, 2), "error": None,
        }
    except urllib.error.HTTPError as exc:
        return {
            "index": index, "ok": False, "why": f"http:{exc.code}",
            "got": None, "finish_reason": None,
            "seconds": round(time.perf_counter() - t0, 2),
            "error": exc.read().decode()[:500],
        }
    except Exception as exc:
        return {
            "index": index, "ok": False, "why": f"request:{type(exc).__name__}",
            "got": None, "finish_reason": None,
            "seconds": round(time.perf_counter() - t0, 2), "error": str(exc)[:500],
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-file", default="/root/.gk")
    ap.add_argument("--mode", choices=["required", "named", "parallel"], required=True)
    ap.add_argument("--thinking", choices=["on", "off"], required=True)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.api_key_file) as f:
        key = f.read().strip()
    started = time.perf_counter()
    rows = [None] * args.limit
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(
                one, args.base_url, key, args.model, args.mode, args.thinking == "on",
                i, args.max_tokens, args.timeout,
            ): i
            for i in range(args.limit)
        }
        for fut in concurrent.futures.as_completed(futures):
            i = futures[fut]
            rows[i] = fut.result()
            r = rows[i]
            print(
                f"{args.mode}/{args.thinking} {i + 1}/{args.limit} "
                f"{'OK' if r['ok'] else 'FAIL'} {r['why']} {r['seconds']}s "
                f"finish={r['finish_reason']} err={r['error']}",
                flush=True,
            )
    passed = sum(bool(r and r["ok"]) for r in rows)
    summary = {
        "mode": args.mode, "thinking": args.thinking, "limit": args.limit,
        "passed": passed, "total": args.limit,
        "seconds": round(time.perf_counter() - started, 2),
        "rows": rows,
        "tool_strict": False,
    }
    with open(args.output, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    brief = {k: summary[k] for k in ("mode", "thinking", "passed", "total", "seconds")}
    print(json.dumps(brief), flush=True)


if __name__ == "__main__":
    main()
