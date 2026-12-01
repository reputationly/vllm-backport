"""Discriminative eval: 8 multi-step word problems + 4 strict-format tasks."""
import json, re, time, requests

PROD = ("http://10.0.0.203", "minimax-m3.1-flash", "gpustack_8253d27d27c9ca15_42f83c01cfaaec807d063ea037c3c956")
LOCAL = ("http://127.0.0.1:19050", "/models/Models/ERNIE-5.5-Flash-Base-BF16", None)
FEWSHOT = """Question: What is 12 * 12?
Answer: 144

Question: A shop sells 3 apples for 6 yuan. How much for 9 apples? Answer with the number only.
Answer: 18

"""

NUM = [
    ("A store sells pens at 3 yuan each, but 2.5 yuan each if you buy 5 or more. How much do 7 pens cost? Number only.", ["17.5", "17.50"]),
    ("A train leaves at 9:40 and arrives at 13:10. How many minutes is the trip? Number only.", ["210"]),
    ("A tank holds 240 liters. It fills at 8 liters per minute and leaks 2 liters per minute at the same time. How many minutes to fill? Number only.", ["40"]),
    ("Ana has 3 times as many marbles as Ben. Together they have 48. How many marbles does Ben have? Number only.", ["12"]),
    ("A recipe for 4 people needs 300 g of rice. How many grams for 10 people? Number only.", ["750"]),
    ("A book costs 45 yuan. Buy 3 get 1 free. What is the effective cost per book when you buy 4? Number only.", ["33.75", "33.8"]),
    ("A car travels 150 km in 2 hours, then 90 km in 1 hour. What is the average speed in km/h? Number only.", ["80"]),
    ("20% of a number is 45. What is the number? Number only.", ["225"]),
]

def norm(s): return re.sub(r"[\s,，。．\.]+", "", s.lower())

def ask_prod(q, max_tokens=512):
    b_, m_, k_ = PROD
    p = {"model": m_, "messages": [{"role": "user", "content": q}], "max_tokens": max_tokens, "temperature": 0.0}
    t0 = time.perf_counter()
    b = requests.post(f"{b_}/v1/chat/completions", json=p, headers={"Authorization": f"Bearer {k_}"}, timeout=300).json()
    dt = time.perf_counter() - t0
    msg = b["choices"][0]["message"]
    return ((msg.get("content") or "") or (msg.get("reasoning_content") or "")), dt, (b.get("usage") or {}).get("completion_tokens", 0)

def ask_local(q, max_tokens=256):
    b_, m_, _ = LOCAL
    p = {"model": m_, "prompt": FEWSHOT + f"Question: {q}\nAnswer:", "max_tokens": max_tokens, "temperature": 0.0, "stop": "\n\n"}
    t0 = time.perf_counter()
    b = requests.post(f"{b_}/v1/completions", json=p, timeout=300).json()
    dt = time.perf_counter() - t0
    return (b["choices"][0].get("text") or ""), dt, (b.get("usage") or {}).get("completion_tokens", 0)

def main() -> int:
    print("========== 多步数学（8 题，只看最终数字） ==========")
    pn, ln = 0, 0
    plat, llat, ptok, ltok = [], [], [], []
    for q, acc in NUM:
        pa, pdt, pt = ask_prod(q)
        la, ldt, lt = ask_local(q)
        pok = any(norm(x) in norm(pa) for x in acc)
        lok = any(norm(x) in norm(la) for x in acc)
        pn += pok; ln += lok
        plat.append(pdt); llat.append(ldt); ptok.append(pt); ltok.append(lt)
        print(f"  prod={'✅' if pok else '❌'} local={'✅' if lok else '❌'} | prod={pa.strip()[:34]!r} | local={la.strip()[:34]!r}")
    print(f"  → minimax {pn}/8 | ERNIE {ln}/8")

    print("\n========== 严格格式（4 题） ==========")
    FMT = [
        ("List three colors. Output ONLY a JSON array of strings, no other text.", "json"),
        ("Reply with exactly two sentences about cats.", "2sent"),
        ("Answer with a single uppercase word: capital of Japan.", "upper"),
        ("Translate 苹果 into English. Output only the word.", "word"),
    ]
    pf = lf = 0
    for q, kind in FMT:
        pa, _, _ = ask_prod(q, 256)
        la, _, _ = ask_local(q, 128)
        def ok(t):
            t = t.strip()
            if kind == "json":
                try:
                    v = json.loads(t); return isinstance(v, list) and len(v) == 3
                except Exception:
                    return False
            if kind == "2sent":
                return len([s for s in re.split(r"(?<=[.!?。！？])\s*", t) if s.strip()]) == 2
            if kind == "upper":
                return t.upper() == t and "TOKYO" in t.upper() and len(t) < 20
            return t.lower().strip(" .'\"") in ("apple",)
        pok, lok = ok(pa), ok(la)
        pf += pok; lf += lok
        print(f"  [{kind:6s}] prod={'✅' if pok else '❌'} local={'✅' if lok else '❌'} | prod={pa.strip()[:40]!r} | local={la.strip()[:40]!r}")
    print(f"  → minimax {pf}/4 | ERNIE {lf}/4")
    print(f"\n合计: minimax {pn+pf}/12 | ERNIE {ln+lf}/12")
    if plat:
        print(f"平均延迟: minimax {sum(plat)/len(plat):.2f}s | ERNIE {sum(llat)/len(llat):.2f}s")
        print(f"平均输出 token: minimax {sum(ptok)/len(ptok):.0f} | ERNIE {sum(ltok)/len(ltok):.0f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
