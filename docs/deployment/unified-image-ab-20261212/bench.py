#!/usr/bin/env python3
"""ggajs 评测：对一个 OpenAI 兼容端点测 TTFT / TPOT / 正确性 / 长上下文 / 图片输入（issue #13）。

只用标准库，在头节点宿主机上跑（python3 >= 3.8），由本机的 run_bench.py 触发。

    python3 bench.py --out DIR [--base http://127.0.0.1:8000] [--model deepseek-v4.1-flash]
        [--perf 1k,8k,32k,100k,300k] [--reps 3] [--out-tokens 256]
        [--acc] [--niah 32k,100k,1m] [--img] [--warmup] [--seed 字符串] [--max-model-len 1048576]

固定的测法（不同参数测出来的数不能比）：
- 速度档位：/v1/completions，输入是 N 个随机 token id（每次请求都不同，命中不了任何缓存），
  单路并发、流式、temperature=0、ignore_eos、输出固定 --out-tokens 个。
  ttft_s = 发出请求到收到第一段文本；tpot_ms = (最后一段 - 第一段) / (输出 token 数 - 1)。
  tps = 1000 / tpot_ms，即生成阶段每秒出多少个 token（不含等第一个 token 的时间）。
- 正确性：GSM8K 固定 50 题（data/gsm8k_50.jsonl），聊天接口、不开思考、temperature=0，4 路并发（不计时）。
- 长上下文：大海捞针。随机句子里埋一句「<城市> 的特殊数字是 <7 位数>」，位置 10% / 50% / 90%。
  流式聊天、不开思考，记 ttft_s（发出请求到收到第一段回答）。发之前用 /tokenize 按聊天格式数 token，
  超过 --max-model-len - 64 就删掉末尾的填充句（不删针）再数，所以 1m 档实际约 100 万 token、不会被拒。
- 图片：模型目录自带的两张图（胡萝卜、玉米），看回答里有没有对应的词。

输出：DIR/raw.jsonl（每条请求一行，含全部计时）、DIR/summary.json（由 raw.jsonl 算出，可用 --resummarize 重算）。
"""
import argparse
import base64
import hashlib
import http.client
import json
import os
import random
import re
import statistics
import sys
import threading
import time
from urllib.parse import urlparse

TIERS = {"1k": 1000, "8k": 8000, "32k": 32000, "100k": 100000, "300k": 300000, "1m": 1000000}
HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.environ.get("IMG_DIR", "/root/models/DeepSeek-V4.1-Flash-1017/inference/examples/images")
IMAGES = [("carrots.jpeg", ["carrot", "胡萝卜"]), ("corn.jpeg", ["corn", "maize", "玉米"])]
TIMEOUT = 4 * 3600


def conn(base):
    u = urlparse(base)
    return http.client.HTTPConnection(u.hostname, u.port or 80, timeout=TIMEOUT)


def post_json(base, path, payload):
    c = conn(base)
    body = json.dumps(payload).encode()
    c.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {data[:500]!r}")
    return json.loads(data)


def stream_completion(base, payload):
    """流式请求，返回计时。任何异常都记在 error 里，不抛。"""
    rec = {"ok": False}
    body = json.dumps(payload).encode()
    t0 = time.perf_counter()
    try:
        c = conn(base)
        c.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            rec["error"] = f"HTTP {r.status}: {r.read()[:500]!r}"
            return rec
        t_first = t_last = t_any = None
        chunks = 0
        usage = None
        text = []
        while True:
            line = r.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                if t_any is None:
                    t_any = time.perf_counter()
                if ch.get("text"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1
                    text.append(ch["text"])
        c.close()
        t_end = time.perf_counter()
        rec.update(total_s=round(t_end - t0, 4), chunks=chunks, usage=usage,
                   text_head="".join(text)[:80])
        if t_first is None or not usage:
            rec["error"] = "no text or no usage in stream"
            return rec
        n_out = usage.get("completion_tokens") or 0
        rec["ttft_s"] = round(t_first - t0, 4)
        # 第一个数据块（文本可能是空的：随机 token 有时解不出可见字符）。只留着排查用，汇总不用它。
        rec["ttft_any_s"] = round(t_any - t0, 4)
        rec["prompt_tokens"] = usage.get("prompt_tokens")
        rec["completion_tokens"] = n_out
        if n_out > 1:
            rec["tpot_ms"] = round((t_last - t_first) / (n_out - 1) * 1e3, 4)
            if t_last > t_first:
                rec["tps"] = round((n_out - 1) / (t_last - t_first), 2)
        rec["ok"] = True
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["total_s"] = round(time.perf_counter() - t0, 4)
    return rec


def chat(base, model, content, max_tokens, thinking=False):
    payload = {"model": model, "messages": [{"role": "user", "content": content}],
               "max_tokens": max_tokens, "temperature": 0,
               "chat_template_kwargs": {"thinking": thinking}}
    t0 = time.perf_counter()
    try:
        out = post_json(base, "/v1/chat/completions", payload)
        msg = out["choices"][0]["message"]
        return {"ok": True, "content": msg.get("content") or "",
                "reasoning": (msg.get("reasoning") or msg.get("reasoning_content") or "")[:2000],
                "usage": out.get("usage"), "total_s": round(time.perf_counter() - t0, 3)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "total_s": round(time.perf_counter() - t0, 3)}


def chat_stream(base, model, content, max_tokens, thinking=False):
    """流式聊天，返回和 chat() 一样的字段，外加 ttft_s（第一段回答或思考文本）。"""
    payload = {"model": model, "messages": [{"role": "user", "content": content}],
               "max_tokens": max_tokens, "temperature": 0, "stream": True,
               "stream_options": {"include_usage": True},
               "chat_template_kwargs": {"thinking": thinking}}
    body = json.dumps(payload).encode()
    t0 = time.perf_counter()
    try:
        c = conn(base)
        c.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            return {"ok": False, "error": f"HTTP {r.status}: {r.read()[:500]!r}",
                    "total_s": round(time.perf_counter() - t0, 3)}
        t_first, usage, text, reasoning = None, None, [], []
        while True:
            line = r.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or ""
                rpiece = d.get("reasoning") or d.get("reasoning_content") or ""
                if (piece or rpiece) and t_first is None:
                    t_first = time.perf_counter()
                text.append(piece)
                reasoning.append(rpiece)
        c.close()
        out = {"ok": t_first is not None, "content": "".join(text), "reasoning": "".join(reasoning)[:2000],
               "usage": usage, "total_s": round(time.perf_counter() - t0, 3),
               "ttft_s": round(t_first - t0, 4) if t_first else None}
        if t_first is None:
            out["error"] = "no text in stream"
        return out
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "total_s": round(time.perf_counter() - t0, 3)}


class Raw:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")
        self.lock = threading.Lock()

    def write(self, rec):
        with self.lock:
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.f.flush()


def rng_for(*parts):
    seed = int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16)
    return random.Random(seed)


# ---------- 速度档位 ----------
def run_perf(args, raw):
    for tier in args.perf:
        n = TIERS[tier]
        for rep in range(args.reps):
            rng = rng_for(args.seed, "perf", tier, rep, time.time_ns())
            ids = [rng.randrange(1000, 120000) for _ in range(n)]
            payload = {"model": args.model, "prompt": ids, "max_tokens": args.out_tokens,
                       "min_tokens": args.out_tokens, "ignore_eos": True, "temperature": 0,
                       "stream": True, "stream_options": {"include_usage": True}}
            rec = stream_completion(args.base, payload)
            rec.update(kind="perf", tier=tier, rep=rep, in_tokens=n, out_tokens=args.out_tokens,
                       ts=time.strftime("%F %T"))
            raw.write(rec)
            print(f"perf {tier} rep{rep}: ok={rec['ok']} ttft={rec.get('ttft_s')}s tpot={rec.get('tpot_ms')}ms tps={rec.get('tps')} "
                  f"prompt={rec.get('prompt_tokens')} out={rec.get('completion_tokens')} {rec.get('error', '')}",
                  flush=True)


# ---------- 正确性 ----------
def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def run_acc(args, raw):
    rows = [json.loads(x) for x in open(os.path.join(HERE, "data", "gsm8k_50.jsonl"), encoding="utf-8")]
    lock = threading.Lock()
    it = iter(rows)

    def work():
        while True:
            with lock:
                row = next(it, None)
            if row is None:
                return
            prompt = (row["question"] + "\n\nSolve step by step. End with a final line of the form "
                      "'Answer: <number>'.")
            r = chat(args.base, args.model, prompt, 1024)
            pred = None
            if r["ok"]:
                m = re.findall(r"Answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", r["content"])
                pred = float(m[-1].replace(",", "")) if m else last_number(r["content"])
            gold = float(row["answer"])
            correct = pred is not None and abs(pred - gold) < 1e-4
            r.update(kind="acc", idx=row["idx"], gold=gold, pred=pred, correct=correct)
            r["content"] = r.get("content", "")[-300:]
            raw.write(r)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("acc done", flush=True)


# ---------- 大海捞针 ----------
WORDS_A = "quiet bright ancient narrow golden hollow distant gentle rapid silver crimson humble vivid frozen".split()
WORDS_N = ("river harbor lantern orchard valley engine library mountain garden bridge market window "
           "meadow tower canyon village island forest").split()
WORDS_V = "follows crosses watches carries reaches shelters reflects surrounds remembers outlasts".split()
CITIES = ["Lisbon", "Nairobi", "Sapporo", "Tallinn", "Cusco", "Tbilisi", "Hobart", "Windhoek", "Bergen"]


def filler(rng, n_chars):
    out, size = [], 0
    while size < n_chars:
        s = (f"The {rng.choice(WORDS_A)} {rng.choice(WORDS_N)} {rng.choice(WORDS_V)} the "
             f"{rng.choice(WORDS_A)} {rng.choice(WORDS_N)} near the {rng.choice(WORDS_N)} "
             f"in year {rng.randrange(1000, 2999)}. ")
        out.append(s)
        size += len(s)
    return out


def count_tokens(args, text):
    out = post_json(args.base, "/tokenize", {"model": args.model, "prompt": text})
    return out["count"]


def count_chat_tokens(args, prompt):
    out = post_json(args.base, "/tokenize", {"model": args.model,
                                             "messages": [{"role": "user", "content": prompt}],
                                             "chat_template_kwargs": {"thinking": False}})
    return out["count"]


def run_niah(args, raw):
    rng0 = rng_for(args.seed, "niah-cal")
    sample = "".join(filler(rng0, 40000))
    try:
        chars_per_tok = len(sample) / count_tokens(args, sample)
    except Exception as e:  # noqa: BLE001
        print(f"niah skipped: tokenize failed: {type(e).__name__}: {e}", flush=True)
        return
    case = 0
    for tier in args.niah:
        target = TIERS[tier]
        for depth in (0.1, 0.5, 0.9):
            rng = rng_for(args.seed, "niah", tier, depth)
            city = CITIES[case % len(CITIES)]
            case += 1
            number = rng.randrange(1000000, 9999999)
            sents = filler(rng, int((target - 200) * chars_per_tok))
            pos = int(len(sents) * depth)
            needle = f"The special magic number for {city} is {number}. "
            limit = args.max_model_len - 64

            def build(ss):
                return ("Below is a long text. Somewhere in it a special magic number is stated.\n\n"
                        + "".join(ss[:pos] + [needle] + ss[pos:])
                        + f"\n\nWhat is the special magic number for {city}? Answer with the number only.")
            prompt = build(sents)
            try:
                n_tok = count_chat_tokens(args, prompt)
                while n_tok > limit:   # 超长：从末尾删填充句（针前后的比例基本不变）
                    drop = int((n_tok - limit) / max(n_tok, 1) * len(sents)) + 50
                    sents = sents[:len(sents) - drop]
                    pos = min(pos, len(sents))
                    prompt = build(sents)
                    n_tok = count_chat_tokens(args, prompt)
            except Exception as e:  # noqa: BLE001  服务挂了时记一条失败，不让整个 bench 中断
                n_tok = None
                r = {"ok": False, "error": f"tokenize: {type(e).__name__}: {e}", "total_s": 0}
            else:
                r = chat_stream(args.base, args.model, prompt, 64)
            found = r["ok"] and str(number) in (r["content"] + r.get("reasoning", ""))
            r.update(kind="niah", tier=tier, depth=depth, number=number, correct=bool(found),
                     counted_tokens=n_tok, prompt_tokens=(r.get("usage") or {}).get("prompt_tokens"),
                     ts=time.strftime("%F %T"))
            r["content"] = r.get("content", "")[:200]
            raw.write(r)
            print(f"niah {tier} depth={depth}: correct={found} prompt_tokens={r['prompt_tokens']} "
                  f"ttft={r.get('ttft_s')}s t={r['total_s']}s answer={r['content'][:40]!r} {r.get('error', '')}",
                  flush=True)


# ---------- 图片 ----------
def run_img(args, raw):
    for name, keys in IMAGES:
        b64 = base64.b64encode(open(os.path.join(IMG_DIR, name), "rb").read()).decode()
        content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                   {"type": "text", "text": "What vegetable is shown in this image? Answer in one or two words."}]
        r = chat(args.base, args.model, content, 64)
        hit = r["ok"] and any(k in r["content"].lower() for k in keys)
        r.update(kind="img", image=name, correct=bool(hit),
                 prompt_tokens=(r.get("usage") or {}).get("prompt_tokens"))
        raw.write(r)
        print(f"img {name}: correct={hit} answer={r.get('content', '')[:60]!r} {r.get('error', '')}", flush=True)


# ---------- 汇总 ----------
def med(xs):
    return round(statistics.median(xs), 4) if xs else None


def summarize(outdir):
    recs = [json.loads(x) for x in open(os.path.join(outdir, "raw.jsonl"), encoding="utf-8")]
    s = {"perf": {}}
    for tier in TIERS:
        rs = [r for r in recs if r["kind"] == "perf" and r["tier"] == tier]
        if not rs:
            continue
        ok = [r for r in rs if r["ok"] and r.get("completion_tokens") == r["out_tokens"]]
        tt = [r["ttft_s"] for r in ok]
        tp = [r["tpot_ms"] for r in ok if "tpot_ms" in r]
        # 从 tpot_ms 算，老的 raw.jsonl（没有 tps 字段）重算汇总时也有
        ps = [round(1e3 / x, 2) for x in tp if x > 0]
        s["perf"][tier] = {
            "n": len(rs), "gen_ok": round(100 * len(ok) / len(rs), 1),
            "prompt_tokens": ok[0]["prompt_tokens"] if ok else None,
            "ttft_s": med(tt), "ttft_s_min": min(tt) if tt else None, "ttft_s_max": max(tt) if tt else None,
            "tpot_ms": med(tp), "tpot_ms_min": min(tp) if tp else None, "tpot_ms_max": max(tp) if tp else None,
            "tps": med(ps), "tps_min": min(ps) if ps else None, "tps_max": max(ps) if ps else None,
        }
    acc = [r for r in recs if r["kind"] == "acc"]
    if acc:
        s["acc"] = round(sum(r["correct"] for r in acc) / len(acc), 4)
        s["acc_n"] = len(acc)
    niah = [r for r in recs if r["kind"] == "niah"]
    if niah:
        s["niah"] = round(100 * sum(r["correct"] for r in niah) / len(niah), 1)
        s["niah_by_tier"] = {t: f"{sum(r['correct'] for r in niah if r['tier'] == t)}/"
                                f"{sum(1 for r in niah if r['tier'] == t)}"
                             for t in sorted({r["tier"] for r in niah})}
        s["niah_ttft_s"] = {t: med([r["ttft_s"] for r in niah if r["tier"] == t and r.get("ttft_s")])
                            for t in sorted({r["tier"] for r in niah})}
    img = [r for r in recs if r["kind"] == "img"]
    if img:
        s["img_ok"] = int(all(r["correct"] for r in img))
        s["img_n"] = len(img)
    json.dump(s, open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--perf", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out-tokens", type=int, default=256)
    ap.add_argument("--acc", action="store_true")
    ap.add_argument("--niah", default="")
    ap.add_argument("--img", action="store_true")
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--seed", default="ggajs")
    ap.add_argument("--max-model-len", type=int, default=1048576)
    ap.add_argument("--resummarize", action="store_true")
    args = ap.parse_args()
    args.perf = [t.lower() for t in args.perf.split(",") if t]
    args.niah = [t.lower() for t in args.niah.split(",") if t]
    os.makedirs(args.out, exist_ok=True)
    if not args.resummarize:
        raw = Raw(os.path.join(args.out, "raw.jsonl"))
        if args.warmup:
            for n in (64, 2000, 2000):
                ids = [random.randrange(1000, 120000) for _ in range(n)]
                r = stream_completion(args.base, {"model": args.model, "prompt": ids, "max_tokens": 64,
                                                  "ignore_eos": True, "temperature": 0, "stream": True,
                                                  "stream_options": {"include_usage": True}})
                print(f"warmup in={n}: ok={r['ok']} ttft={r.get('ttft_s')} tpot={r.get('tpot_ms')} "
                      f"{r.get('error', '')}", flush=True)
        if args.perf:
            run_perf(args, raw)
        if args.img:
            run_img(args, raw)
        if args.acc:
            run_acc(args, raw)
        if args.niah:
            run_niah(args, raw)
    print(json.dumps(summarize(args.out), ensure_ascii=False, indent=1))
