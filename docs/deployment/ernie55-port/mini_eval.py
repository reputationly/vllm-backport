"""24-item objective mini-eval: minimax (chat) vs ERNIE Base (few-shot completions)."""
import json
import re
import time
import requests

PROD = ("http://10.0.0.203", "minimax-m3.1-flash", "gpustack_8253d27d27c9ca15_42f83c01cfaaec807d063ea037c3c956")
LOCAL = ("http://127.0.0.1:19050", "/models/Models/ERNIE-5.5-Flash-Base-BF16", None)

# (question, list of acceptable answer strings, kind)
ITEMS = [
    ("What is 13 * 17? Answer with the number only.", ["221"], "math"),
    ("What is 144 / 12? Answer with the number only.", ["12"], "math"),
    ("What is 2^10? Answer with the number only.", ["1024"], "math"),
    ("What is 15% of 240? Answer with the number only.", ["36"], "math"),
    ("A shirt costs 80 yuan and is discounted 25%. What is the final price in yuan? Number only.", ["60"], "math"),
    ("How many minutes are there in 2.5 hours? Number only.", ["150"], "math"),
    ("What is the capital of Australia? One word.", ["canberra"], "knowledge"),
    ("What is the capital of Canada? One word.", ["ottawa"], "knowledge"),
    ("Which planet is known as the Red Planet? One word.", ["mars"], "knowledge"),
    ("What is the chemical symbol for gold? One word.", ["au", "aurum"], "knowledge"),
    ("Who wrote 'Romeo and Juliet'? Answer with the surname only.", ["shakespeare"], "knowledge"),
    ("What is the largest ocean on Earth? One word.", ["pacific"], "knowledge"),
    ("If today is Wednesday, what day is it in 3 days? One word.", ["saturday"], "reason"),
    ("Tom is 3 years older than Anna. Anna is 12. How old is Tom? Number only.", ["15"], "reason"),
    ("A box has 4 red and 6 blue balls. What fraction are red? Answer like 2/5.", ["2/5", "0.4"], "reason"),
    ("Sort these numbers ascending: 9, 3, 14, 7. Comma separated.", ["3,7,9,14", "3, 7, 9, 14", "3,7,9,14."], "reason"),
    ("请用一句话解释什么是光合作用。", ["光合作用"], "chinese"),
    ("中国的首都是哪里？只回答城市名。", ["北京"], "chinese"),
    ("'亡羊补牢'是什么意思？用一句话回答。", ["羊", "补救", "及时"], "chinese"),
    ("Write a Python expression that gives the length of list xs. Code only.", ["len(xs)"], "code"),
    ("Write a Python expression that reverses string s. Code only.", ["s[::-1]", "reversed"], "code"),
    ("In Python, what does len('abc') return? Number only.", ["3"], "code"),
    ("Write a SQL clause that returns the first 5 rows. Two words.", ["limit 5"], "code"),
    ("What is the time complexity of binary search? Answer like O(log n).", ["o(log n)", "log n", "ologn"], "code"),
]

FEWSHOT = """Question: What is 12 * 12?
Answer: 144

Question: Name the capital of Italy.
Answer: Rome

"""

def norm(s: str) -> str:
    return re.sub(r"[\s,，。．\.]+", "", s.lower())

def call_prod(q, max_tokens=64):
    base, model, key = PROD
    p = {"model": model, "messages": [{"role": "user", "content": q}], "max_tokens": max_tokens, "temperature": 0.0}
    t0 = time.perf_counter()
    b = requests.post(f"{base}/v1/chat/completions", json=p, headers={"Authorization": f"Bearer {key}"}, timeout=300).json()
    dt = time.perf_counter() - t0
    return (b["choices"][0]["message"].get("content") or ""), dt

def call_local(q, max_tokens=64):
    base, model, _ = LOCAL
    p = {"model": model, "prompt": FEWSHOT + f"Question: {q}\nAnswer:", "max_tokens": max_tokens,
         "temperature": 0.0, "stop": "\n\n"}
    t0 = time.perf_counter()
    b = requests.post(f"{base}/v1/completions", json=p, timeout=300).json()
    dt = time.perf_counter() - t0
    return (b["choices"][0].get("text") or ""), dt

def score(answer: str, accepts) -> bool:
    a = norm(answer)
    return any(norm(x) in a for x in accepts)

def main() -> int:
    rows = []
    for q, accepts, kind in ITEMS:
        try:
            pa, pdt = call_prod(q)
        except Exception as e:  # noqa: BLE001
            pa, pdt = f"[ERR {e}]", 0.0
        try:
            la, ldt = call_local(q)
        except Exception as e:  # noqa: BLE001
            la, ldt = f"[ERR {e}]", 0.0
        ps, ls = score(pa, accepts), score(la, accepts)
        rows.append({"kind": kind, "q": q, "prod": pa.strip()[:60], "local": la.strip()[:60],
                     "prod_ok": ps, "local_ok": ls, "prod_s": round(pdt, 2), "local_s": round(ldt, 2)})
        print(f"[{kind:9s}] prod={'✅' if ps else '❌'} local={'✅' if ls else '❌'} | "
              f"prod={pa.strip()[:36]!r} | local={la.strip()[:36]!r}", flush=True)
    total = len(rows)
    print(f"\nprod  correct: {sum(r['prod_ok'] for r in rows)}/{total}")
    print(f"local correct: {sum(r['local_ok'] for r in rows)}/{total}")
    for kind in sorted({r["kind"] for r in rows}):
        sub = [r for r in rows if r["kind"] == kind]
        print(f"  {kind:9s} prod {sum(r['prod_ok'] for r in sub)}/{len(sub)}  local {sum(r['local_ok'] for r in sub)}/{len(sub)}")
    print(f"avg latency prod {sum(r['prod_s'] for r in rows)/total:.2f}s  local {sum(r['local_s'] for r in rows)/total:.2f}s")
    json.dump(rows, open("/tmp/mini_eval.json", "w"))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
