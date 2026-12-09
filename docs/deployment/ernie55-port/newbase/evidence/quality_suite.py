"""Whole-model quality suite for the new-base vs old-image A/B.

Three parts, all run against a served endpoint:
  1. needle-in-a-haystack at several lengths/depths (keyword answer);
  2. long-document perplexity (mean token logprob of a fixed document);
  3. a 50-item question set scored by expected keywords.

Usage: python3 quality_suite.py --ip 10.0.0.229 --port 19860 --tag newbase
"""

from __future__ import annotations

import argparse
import json
import math
import random
import urllib.error
import urllib.request
import uuid

FILLER = (
    "The valley was quiet that morning, and the river ran slowly past the old mill. "
    "Shepherds walked their flocks along the ridge while the clouds gathered above. "
)

NEEDLE = "The secret access code for the northern gate is {code}."

QUESTIONS = [
    ("法国的首都是哪座城市？只回答城市名。", ["巴黎"]),
    ("日本的首都是哪座城市？只回答城市名。", ["东京", "東京"]),
    ("水的化学式是什么？", ["H2O", "h2o"]),
    ("光在真空中的速度约为每秒多少公里？给出数字。", ["299792", "300000", "30万"]),
    ("一年有多少个月？", ["12", "十二"]),
    ("中国的货币叫什么？", ["人民币", "元"]),
    ("地球上最大的海洋是哪个？", ["太平洋"]),
    ("《红楼梦》的作者是谁？", ["曹雪芹"]),
    ("硅的化学元素符号是什么？", ["Si"]),
    ("太阳系中最大的行星是哪颗？", ["木星"]),
    ("7 乘以 8 等于多少？只给数字。", ["56"]),
    ("123 加 456 等于多少？只给数字。", ["579"]),
    ("100 减去 37 等于多少？只给数字。", ["63"]),
    ("144 除以 12 等于多少？只给数字。", ["12"]),
    ("2 的 10 次方是多少？只给数字。", ["1024"]),
    ("17 是质数吗？回答是或不是。", ["是"]),
    ("21 是质数吗？回答是或不是。", ["不是", "否"]),
    ("一个三角形内角和是多少度？", ["180"]),
    ("正方形有几条边？", ["4", "四"]),
    ("一小时有多少秒？", ["3600"]),
    ("请用一句话解释什么是光合作用。", ["植物", "光"]),
    ("请用一句话解释什么是通货膨胀。", ["物价", "货币"]),
    ("“画蛇添足”是什么意思？", ["多余", "多此一举"]),
    ("“守株待兔”比喻什么？", ["侥幸", "不劳而获"]),
    ("把“今天天气很好”翻译成英文。", ["weather", "nice", "good"]),
    ("把“我喜欢读书”翻译成英文。", ["like reading", "enjoy reading", "love reading"]),
    ("“三人行，必有我师”出自哪里？", ["论语"]),
    ("中文里“电脑”指的是什么？", ["计算机", "computer"]),
    ("请给出一个以“春”字开头的成语。", ["春"]),
    ("“一石二鸟”对应的英文表达是什么？", ["two birds", "kill two"]),
    ("如果所有的猫都是动物，而咪咪是猫，那么咪咪是什么？", ["动物"]),
    ("如果 A 比 B 高，B 比 C 高，那么谁最高？", ["A"]),
    ("有三个盒子，只有一个有球，第一个盒子是空的，第二个也是空的，球在哪？", ["第三个", "第三"]),
    ("如果今天是星期三，三天后是星期几？", ["星期六", "周六"]),
    ("把 3, 1, 4, 1, 5 从小到大排序。", ["1, 1, 3, 4, 5", "1 1 3 4 5"]),
    ("请只回答“好”这个字。", ["好"]),
    ("请用不超过五个字回答：你是谁？", ["助手", "AI", "模型"]),
    ("请输出 JSON：{{\"a\": 1}}。", ["a", "1"]),
    ("请把下面这句话改成否定句：他今天来了。", ["没有", "没来", "不"]),
    ("请数一数“振兴中华”有几个字？只给数字。", ["4", "四"]),
    ("Python 里用于定义函数的关键字是什么？", ["def"]),
    ("HTTP 状态码 404 表示什么？", ["找不到", "not found", "未找到"]),
    ("GPU 和 CPU 的主要区别是什么？简述。", ["并行", "核心"]),
    ("什么是 MoE 模型？简述。", ["专家", "expert"]),
    ("Transformer 的核心机制叫什么？", ["注意力", "attention"]),
    ("请给出一个 Linux 下查看磁盘用量的命令。", ["df"]),
    ("请给出一个 git 查看提交历史的命令。", ["git log"]),
    ("请写出 1 到 10 的和。只给数字。", ["55"]),
    ("请写出圆周率前三位小数。", ["3.14"]),
    ("一年中哪个月份的天数最少（非闰年）？", ["2", "二"]),
    ("请用一句话说明什么是机器学习。", ["数据", "学习"]),
]


def post(ip: str, port: int, payload: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(
        f"http://{ip}:{port}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())


def needle_test(ip, port, length_tokens, depth, seed):
    rng = random.Random(seed)
    code = f"AR-{rng.randint(100000, 999999)}"
    # ~9 tokens per filler sentence; place the needle at the requested depth.
    # FILLER is ~170 chars ≈ 35 tokens per copy (measured): using //9 overshot 3-4x
    # and turned the 32K/60K cases into HTTP 400s.
    sentences = max(8, length_tokens // 35)
    pos = int(sentences * depth)
    parts = [FILLER] * sentences
    parts[pos] = NEEDLE.format(code=code) + " "
    # A unique nonce at the *front* makes the whole prefix distinct, so prefix
    # caching cannot replay an earlier prefill (which produced empty answers).
    nonce = f"[session {uuid.uuid4()}] "
    prompt = nonce + "".join(parts) + "\nWhat is the secret access code for the northern gate?"
    try:
        out = post(ip, port, {"model": MODEL, "prompt": prompt, "max_tokens": 96, "temperature": 0})
    except urllib.error.HTTPError as exc:
        return None, f"HTTP {exc.code}"
    choice = out["choices"][0]
    text = choice.get("text") or ""
    # Keep the raw snippet in the report: an empty answer and a truncated one look
    # the same in a boolean, and the first run wrongly reported "no retrieval"
    # while the model had answered after a preamble.
    detail = f"[{choice.get('finish_reason')}] {text[:120]}".replace("\n", " ")
    return (code in text), detail


def ppl_test(ip, port):
    doc = (FILLER.strip() + " ") * 400
    try:
        out = post(ip, port, {"model": MODEL, "prompt": doc, "max_tokens": 1,
                              "temperature": 0, "echo": True, "logprobs": 1})
    except urllib.error.HTTPError as exc:
        return float("nan"), f"HTTP {exc.code}"
    lps = [x for x in out["choices"][0]["logprobs"]["token_logprobs"] if x is not None]
    mean_lp = sum(lps) / max(len(lps), 1)
    return math.exp(-mean_lp), len(lps)


def qa_test(ip, port):
    hits = 0
    misses = []
    for question, keys in QUESTIONS:
        try:
            out = post(ip, port, {"model": MODEL, "prompt": question, "max_tokens": 64,
                                  "temperature": 0})
        except urllib.error.HTTPError as exc:
            misses.append((question, f"HTTP {exc.code}"))
            continue
        text = out["choices"][0]["text"]
        if any(k.lower() in text.lower() for k in keys):
            hits += 1
        else:
            misses.append((question, text[:60].replace("\n", " ")))
    return hits, len(QUESTIONS), misses


MODEL = "ernie55"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="ernie55")
    ap.add_argument("--maxlen", type=int, default=60_000)
    ap.add_argument("--only", default="all", choices=("all", "needle", "ppl", "qa"))
    args = ap.parse_args()
    global MODEL
    MODEL = args.model

    result: dict[str, object] = {"tag": args.tag}
    if args.only in ("all", "needle"):
        _needle_section(args, result)
def _needle_section(args, result):
    print(f"[{args.tag}] needle tests", flush=True)
    rows = []
    for length in (8_000, 32_000, min(60_000, args.maxlen)):
        for depth in (0.1, 0.5, 0.9):
            try:
                ok, detail = needle_test(args.ip, args.port, length, depth,
                                         seed=length + int(depth * 10))
            except Exception as exc:  # noqa: BLE001 - keep going on server errors
                ok, detail = None, f"{type(exc).__name__}: HTTP 500"
            rows.append({"len": length, "depth": depth, "ok": ok, "detail": detail})
            print(f"  len~{length:6d} depth={depth:.1f} -> {ok} {'' if ok else detail}", flush=True)
    result["needle"] = rows
    ok_count = sum(1 for r in rows if r["ok"])
    result["needle_pass_rate"] = ok_count / len(rows)
    print(f"[{args.tag}] needle pass {ok_count}/{len(rows)}", flush=True)

    if args.only in ("all", "ppl"):
        ppl, n = ppl_test(args.ip, args.port)
        result["ppl"] = ppl
        print(f"[{args.tag}] long-doc PPL = {ppl:.4f} over {n} tokens", flush=True)

    if args.only in ("all", "qa"):
        hits, total, misses = qa_test(args.ip, args.port)
        result["qa"] = {"hits": hits, "total": total, "misses": misses}
        print(f"[{args.tag}] QA {hits}/{total}", flush=True)

    path = f"/root/quality_{args.tag}.json"
    with open(path, "w") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    print(f"[{args.tag}] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
