#!/usr/bin/env python3
"""ggajs #16：两种配置的「结果是否一致」对照。只用标准库，在头节点上跑。

    python3 refcheck.py --out ref-<配置名>.json [--base http://127.0.0.1:8000]     # 采集
    python3 refcheck.py --compare a.json b.json                                   # 对比

采集：固定的一组请求（每次都一样），greedy（temperature=0）、不开思考、带 logprobs（每个位置前 5 个候选）：
- 短输入 8 条；
- 长输入 4 条（约 9k token，跨多个 prefill 分块，问文中写的储物柜密码）；
- 超长输入 1 条（约 60k token，同样问密码）；
- 图片 1 条（模型目录自带的胡萝卜图）。
一次只发一条。

对比的标准（参照上游 vllm-project/vllm#66025）：
- 短输入：文本完全一致，首 token 的 logprob 差 < 0.01；
- 长 / 超长输入：密码答对，首 token 的第一候选一致；候选的 logprob 允许有差别（replay 只算最后 128 行，
  矩阵形状变了，计算顺序也变），报告最大差值；
- 图片：答出胡萝卜。
"""
import argparse
import base64
import http.client
import json
import random
import sys
import time
from urllib.parse import urlparse

IMG = "/root/models/DeepSeek-V4.1-Flash-1017/inference/examples/images/carrots.jpeg"
SHORT = [
    "What is 17 * 23? Answer with the number only.",
    "Name the capital of Australia in one word.",
    "用一句话解释什么是光合作用。",
    "Write a Python one-liner that reverses a string s.",
    "Translate to French: The weather is nice today.",
    "List three prime numbers greater than 50, comma separated.",
    "把「海内存知己」的下一句写出来。",
    "Is 2027 a leap year? Answer yes or no, then give one short reason.",
]
A = "quiet bright ancient narrow golden hollow distant gentle rapid silver crimson humble vivid frozen".split()
N = "river harbor lantern orchard valley engine library mountain garden bridge market window meadow tower".split()
V = "follows crosses watches carries reaches shelters reflects surrounds remembers outlasts".split()


def long_prompt(seed, n_sent, depth):
    rng = random.Random(seed)
    code = rng.randrange(100000, 999999)
    locker = rng.randrange(100, 999)
    sents = [f"The {rng.choice(A)} {rng.choice(N)} {rng.choice(V)} the {rng.choice(A)} {rng.choice(N)} "
             f"near the {rng.choice(N)} in year {rng.randrange(1000, 2999)}. " for _ in range(n_sent)]
    sents.insert(int(n_sent * depth), f"The code for locker {locker} is {code}. ")
    text = ("Below is a long text. Somewhere in it a locker code is stated.\n\n" + "".join(sents)
            + f"\n\nWhat is the code for locker {locker}? Answer with the number only.")
    return text, str(code)


def cases():
    out = [{"id": f"short{i}", "kind": "short", "content": p, "max_tokens": 48} for i, p in enumerate(SHORT)]
    for i, depth in enumerate((0.1, 0.4, 0.6, 0.9)):
        text, code = long_prompt(f"long{i}", 520, depth)          # 约 9k token
        out.append({"id": f"long{i}", "kind": "long", "content": text, "expect": code, "max_tokens": 16})
    text, code = long_prompt("xlong0", 3500, 0.5)                 # 约 60k token
    out.append({"id": "xlong0", "kind": "long", "content": text, "expect": code, "max_tokens": 16})
    b64 = base64.b64encode(open(IMG, "rb").read()).decode()
    out.append({"id": "img0", "kind": "img", "expect": "carrot", "max_tokens": 16, "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": "What vegetable is shown in this image? Answer in one or two words."}]})
    return out


def ask(base, model, case):
    u = urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
    payload = {"model": model, "messages": [{"role": "user", "content": case["content"]}],
               "max_tokens": case["max_tokens"], "temperature": 0, "logprobs": True, "top_logprobs": 5,
               "chat_template_kwargs": {"thinking": False}}
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode(),
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    rec = {"id": case["id"], "kind": case["kind"], "expect": case.get("expect"), "http": r.status,
           "total_s": round(time.perf_counter() - t0, 3)}
    if r.status != 200:
        rec["error"] = data[:500].decode(errors="replace")
        return rec
    ch = json.loads(data)["choices"][0]
    rec["text"] = ch["message"].get("content") or ""
    rec["prompt_tokens"] = json.loads(data)["usage"]["prompt_tokens"]
    lp = (ch.get("logprobs") or {}).get("content") or []
    rec["tokens"] = [[t["token"], round(t["logprob"], 5)] for t in lp]
    rec["first_top"] = [[t["token"], round(t["logprob"], 5)] for t in (lp[0]["top_logprobs"] if lp else [])]
    return rec


def compare(pa, pb):
    a = {r["id"]: r for r in json.load(open(pa, encoding="utf-8"))["records"]}
    b = {r["id"]: r for r in json.load(open(pb, encoding="utf-8"))["records"]}
    bad = 0
    print(f"{'id':8} {'文本一致':8} {'首token第一候选':14} {'首token logprob差':16} {'前5候选最大差':12} 判定")
    for cid, ra in a.items():
        rb = b.get(cid)
        if rb is None or "error" in ra or "error" in rb:
            print(f"{cid:8} 缺失或请求失败  ->  不过")
            bad += 1
            continue
        same_text = ra["text"] == rb["text"]
        top1 = bool(ra["first_top"]) and bool(rb["first_top"]) and ra["first_top"][0][0] == rb["first_top"][0][0]
        d_first = abs(ra["tokens"][0][1] - rb["tokens"][0][1]) if ra["tokens"] and rb["tokens"] else float("nan")
        da, db = dict(map(tuple, ra["first_top"])), dict(map(tuple, rb["first_top"]))
        shared = [abs(da[k] - db[k]) for k in da if k in db]
        d_top = max(shared) if shared else float("nan")
        if ra["kind"] == "short":
            ok = same_text and top1 and d_first < 0.01
        else:
            exp = (ra.get("expect") or "").lower()
            ok = top1 and exp in ra["text"].lower() and exp in rb["text"].lower()
        bad += not ok
        print(f"{cid:8} {str(same_text):8} {str(top1):14} {d_first:<16.4f} {d_top:<12.4f} {'过' if ok else '不过'}")
    print(f"\n不过的条数: {bad} / {len(a)}")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        sys.exit(1 if compare(*args.compare) else 0)
    records = []
    for case in cases():
        rec = ask(args.base, args.model, case)
        records.append(rec)
        print(f"{rec['id']}: http={rec['http']} prompt={rec.get('prompt_tokens')} t={rec['total_s']}s "
              f"text={rec.get('text', rec.get('error', ''))[:60]!r}", flush=True)
    json.dump({"ts": time.strftime("%F %T"), "records": records}, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
