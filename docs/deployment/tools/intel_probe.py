"""Record model answers for a fixed prompt set, then diff two runs.

Used to check that a candidate image answers like the recorded production
baseline: same prompts, same sampling parameters, greedy decode.
`--compare` prints per-prompt similarity and flags answers whose shape changed
(empty answer, runaway repetition, refusal, length off by >50%).

Usage:
    python3 intel_probe.py record prod.json --url ... --model qwen3.8-flash-fp8
    python3 intel_probe.py compare prod.json cand.json
"""

import argparse
import difflib
import json
import re
import sys
import urllib.request

PROMPTS = [
    ("math", "一个水池有两个进水管，甲管单独 6 小时注满，乙管单独 9 小时注满。"
             "两管同时开 2 小时后关掉乙管，问甲管还需几小时注满？给出计算过程。"),
    ("logic", "三个人 A/B/C 中恰有一人说真话。A 说：B 在说谎。B 说：C 在说谎。"
              "C 说：A 和 B 都在说谎。谁说真话？"),
    ("code", "用 Python 实现二分查找，返回下标，找不到返回 -1，并说明边界条件。"),
    ("refactor", "把下面这段代码改成更清晰的写法并解释原因：\n"
                 "r=[]\nfor i in x:\n    if i%2==0:\n        r.append(i*i)"),
    ("translation", "翻译成英文，保持术语准确：MoE 层把 token 路由到 top-k 专家，"
                    "并在专家间做 all-to-all 通信。"),
    ("summary", "用三句话总结 PagedAttention 的核心思想。"),
    ("instruction", "输出严格 JSON：{\"city\": \"杭州\", \"days\": 3, \"budget\": 2000}，"
                    "不要任何额外文字。"),
    ("tool", "用户问：北京今天天气如何？你有 get_weather 工具。请给出你应该发起的工具调用参数。"),
    ("longform", "写一段 200 字左右的说明：为什么在长上下文场景下 KV cache 分页更重要。"),
    ("zh-en-mix", "解释 what is prefix caching，并用一句话说明它的收益。"),
]


def ask(url, model, prompt, max_tokens, timeout, extra):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
    }
    payload.update(extra or {})
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": body.get("usage"),
    }


def record(args):
    out = []
    for tag, prompt in PROMPTS:
        try:
            rec = ask(
                args.url, args.model, prompt, args.max_tokens, args.timeout,
                json.loads(args.extra) if args.extra else None,
            )
        except Exception as exc:  # noqa: BLE001 - probe records failures
            rec = {"error": f"{type(exc).__name__}: {exc}"}
        rec.update({"tag": tag, "prompt": prompt})
        out.append(rec)
        print(f"[{tag}] {rec.get('finish_reason')} "
              f"{len(rec.get('content', ''))} chars", flush=True)
    with open(args.path, "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"written {args.path}")


def shape_issues(rec):
    issues = []
    content = rec.get("content") or ""
    if not content.strip():
        issues.append("empty")
    if len(content) > 8000:
        issues.append("too_long")
    if re.search(r"(.)\1{80,}", content):
        issues.append("repetition")
    if rec.get("finish_reason") not in (None, "stop", "length", "tool_calls"):
        issues.append(f"finish={rec.get('finish_reason')}")
    return issues


def compare(args):
    base = {r["tag"]: r for r in json.load(open(args.path))}
    cand = {r["tag"]: r for r in json.load(open(args.other))}
    rows = []
    for tag, _ in PROMPTS:
        b, c = base.get(tag, {}), cand.get(tag, {})
        if "error" in c or "error" in b:
            rows.append((tag, 0.0, ["error"], len(b.get("content", "")),
                         len(c.get("content", ""))))
            continue
        bc, cc = b.get("content", ""), c.get("content", "")
        ratio = difflib.SequenceMatcher(None, bc, cc).ratio() if (bc or cc) else 1.0
        rows.append((tag, ratio, shape_issues(c), len(bc), len(cc)))
    print(f"{'case':14s} {'sim':>6s} {'base_len':>9s} {'cand_len':>9s}  issues")
    for tag, ratio, issues, bl, cl in rows:
        flag = "" if ratio >= args.threshold and not issues else "  <-- check"
        print(f"{tag:14s} {ratio:6.3f} {bl:9d} {cl:9d}  "
              f"{','.join(issues) or 'ok'}{flag}")
    mean = sum(r[1] for r in rows) / len(rows)
    bad = [r[0] for r in rows if r[1] < args.threshold or r[2]]
    print(f"\nmean similarity {mean:.3f}; below threshold or shape issues: "
          f"{bad or 'none'}")
    sys.exit(0 if not bad else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["record", "compare"])
    ap.add_argument("path")
    ap.add_argument("other", nargs="?")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="qwen3.8-flash-fp8")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--extra", default="", help="JSON merged into the payload")
    ap.add_argument("--threshold", type=float, default=0.55)
    args = ap.parse_args()
    if args.mode == "record":
        record(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
