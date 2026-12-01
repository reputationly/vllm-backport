"""5 multi-turn scenarios; chat mode + robust trimming; auto-check the first answer."""
import re, requests
CHAT = "http://127.0.0.1:19050"
MODEL = "/models/Models/ERNIE-5.5-Flash-Base-BF16"

def trim(t: str) -> str:
    for sep in ("<|ernie:im_end|>", "<|ERNIE_MASK|>", "\nuser\n", "\nUser:", "\nassistant", "assistant"):
        t = t.split(sep)[0]
    t = re.split(r"\n\s*\n", t.strip())[0]
    return t.strip()

def ask(msgs, max_tokens=200):
    b = requests.post(f"{CHAT}/v1/chat/completions", json={"model": MODEL, "messages": msgs,
        "max_tokens": max_tokens, "temperature": 0.0}, timeout=300).json()
    if "choices" not in b: return "[ERR]"
    return b["choices"][0]["message"].get("content") or ""

CASES = [
    ("猫腿", [("I have 3 cats, each with 4 legs.", "Noted."), ("How many legs in total? Number only.", "12")], "12"),
    ("姓名+乘法", [("My name is Xiaoming and my favourite number is 9.", "Hi Xiaoming."), ("My name and favourite number times 3?", "Xiaoming, 27")], "27"),
    ("涨价", [("One ticket costs 40 yuan.", "OK."), ("The price rose 25%. New price? Number only.", "50")], "50"),
    ("单位换算", [("The box weighs 2.5 kilograms.", "OK."), ("How many grams is that? Number only.", "2500")], "2500"),
    ("指代消解", [("Anna is taller than Ben. Ben is taller than Carl.", "Understood."), ("Who is the shortest? Name only.", "Carl")], "carl"),
]
ok = 0
for name, turns, expect in CASES:
    msgs = []
    for u, a in turns:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    first_q = msgs[-2]["content"]; msgs = msgs[:-2]
    msgs += [{"role": "user", "content": turns[-1][0]}]
    raw = ask(msgs)
    clean = trim(raw)
    good = expect.lower() in clean.lower()
    ok += good
    print(f"[{name}] {'✅' if good else '❌'} 原答={clean[:60]!r}  (raw 尾部={raw.strip()[len(clean):len(clean)+40]!r})")
print(f"\n多轮正确率: {ok}/{len(CASES)}")
