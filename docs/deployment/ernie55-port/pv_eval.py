"""Preview(BF16, 20卡) 上的客观题评测 + 简单性能测量（与现网 minimax 同一套题）。"""
import json, re, time, urllib.request

BASE = "http://127.0.0.1:19170"
MODEL = "ernie55-preview"

def chat(q, max_tokens=1024, thinking=None):
    p = {"model": MODEL, "messages": [{"role": "user", "content": q}],
         "max_tokens": max_tokens, "temperature": 0.0}
    if thinking is not None:
        p["chat_template_kwargs"] = {"enable_thinking": thinking}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(p).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        b = json.loads(r.read())
    dt = time.perf_counter() - t0
    m = b["choices"][0]["message"]
    return (m.get("content") or ""), dt, (b.get("usage") or {})

def norm(s): return re.sub(r"[\s,，。．\.]+", "", (s or "").lower())

NUM = [
    ("What is 13 * 17? Answer with the number only.", ["221"]),
    ("A store sells pens at 3 yuan each, but 2.5 yuan each if you buy 5 or more. How much do 7 pens cost? Number only.", ["17.5"]),
    ("A train leaves at 9:40 and arrives at 13:10. How many minutes is the trip? Number only.", ["210"]),
    ("A tank holds 240 liters, fills at 8 L/min and leaks 2 L/min. Minutes to fill? Number only.", ["40"]),
    ("Ana has 3 times as many marbles as Ben; together 48. How many does Ben have? Number only.", ["12"]),
    ("A recipe for 4 people needs 300 g rice. Grams for 10 people? Number only.", ["750"]),
    ("A book costs 45 yuan, buy 3 get 1 free. Effective cost per book when buying 4? Number only.", ["33.75"]),
    ("A car travels 150 km in 2 h, then 90 km in 1 h. Average speed km/h? Number only.", ["80"]),
    ("20% of a number is 45. What is the number? Number only.", ["225"]),
]
KNOW = [
    ("What is the capital of Australia? One word.", ["canberra"]),
    ("Which planet is the Red Planet? One word.", ["mars"]),
    ("Chemical symbol for gold? One word.", ["au"]),
    ("Largest ocean on Earth? One word.", ["pacific"]),
]
ZH = [
    ("请用一句话解释什么是光合作用。", ["光合作用"]),
    ("中国的首都是哪里？只回答城市名。", ["北京"]),
    ("'亡羊补牢'是什么意思？一句话。", ["羊", "补救"]),
]
CODE = [
    ("Write a Python expression giving the length of list xs. Code only.", ["len(xs)"]),
    ("Write a Python expression reversing string s. Code only.", ["s[::-1]"]),
    ("What does len('abc') return? Number only.", ["3"]),
]
FMT = [
    ("List three colors. Output ONLY a JSON array of strings.", "json"),
    ("Reply with exactly two sentences about cats.", "2sent"),
    ("Answer with a single uppercase word: capital of Japan.", "upper"),
]

def fmt_ok(t, kind):
    t = (t or "").strip()
    if kind == "json":
        try:
            v = json.loads(t); return isinstance(v, list) and len(v) == 3
        except Exception: return False
    if kind == "2sent":
        return len([s for s in re.split(r"(?<=[.!?。！？])\s*", t) if s.strip()]) == 2
    return t.upper() == t and "TOKYO" in t.upper() and len(t) < 20

def run(name, items, kind="num", thinking=None):
    ok = 0; lat = []; rtok = 0
    for it in items:
        q, acc = it[0], it[1]
        try:
            txt, dt, u = chat(q, 1024, thinking)
            good = fmt_ok(txt, acc) if kind == "fmt" else any(norm(a) in norm(txt) for a in acc)
        except Exception as e:  # noqa: BLE001
            txt, dt, u, good = f"[ERR {type(e).__name__}]", 0, {}, False
        ok += good; lat.append(dt)
        rtok += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        print(f"  {'✅' if good else '❌'} {txt.strip()[:44]!r}  ({dt:.1f}s)", flush=True)
    print(f"  → {name}: {ok}/{len(items)}  平均 {sum(lat)/max(len(lat),1):.1f}s  reasoning_tokens={rtok}")
    return ok, len(items)

print("=== 多步数学（9） ===");  a = run("多步数学", NUM, "num")
print("=== 常识（4） ===");      b = run("常识", KNOW, "num")
print("=== 中文（3） ===");      c = run("中文", ZH, "num")
print("=== 代码（3） ===");      d = run("代码", CODE, "num")
print("=== 严格格式（3） ===");  e = run("格式", FMT, "fmt")
tot = a[0]+b[0]+c[0]+d[0]+e[0]; n = a[1]+b[1]+c[1]+d[1]+e[1]
print(f"\n总计: {tot}/{n}")

print("\n=== 性能（关闭思考，单流/并发） ===")
for conc in (1, 8):
    import concurrent.futures as cf
    q = "What is 2+2? Number only."
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(conc) as ex:
        rs = list(ex.map(lambda _: chat(q, 32, False), range(conc)))
    wall = time.perf_counter() - t0
    toks = sum((u.get("completion_tokens") or 0) for _t, _d, u in rs)
    print(f"  conc={conc}: wall={wall:.2f}s  吞吐={toks/wall:.1f} tok/s  单请求均值={sum(d for _t,d,_u in rs)/conc:.2f}s")
