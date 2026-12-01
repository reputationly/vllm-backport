"""Official template + ignore_eos + client-side trim: full 5-task check."""
import re
import requests
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

BASE = "http://127.0.0.1:19050"
MODEL = "/models/Models/ERNIE-5.5-Flash-Base-BF16"
TEMPLATE = open("/tmp/ernie55_official.jinja").read()
tok = PreTrainedTokenizerFast(
    tokenizer_object=Tokenizer.from_file("/w4a16/tok_fixed/tokenizer.json"),
    eos_token="<|ERNIE_MASK|>", pad_token="<|ERNIE_PAD|>", chat_template=TEMPLATE)

def trim(text: str) -> str:
    text = text.split("<|ernie:im_end|>")[0].split("<|ERNIE_endofprompt|>")[0]
    text = text.split("<|ERNIE_MASK|>")[0]
    # 取第一个空行前的内容；若没有空行则整段
    text = re.split(r"\n\s*\n", text.strip())[0]
    return text.strip()

TASKS = [
    "What is 13 * 17? Reply with just the number.",
    "A train travels 60 km in 45 minutes. How far in 2 hours? One short sentence.",
    "请用一句话解释什么是光合作用。",
    "Write a Python one-liner that reverses a list named xs.",
    "Name the capitals of France, Japan and Australia, one line each.",
]
for q in TASKS:
    prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    body = {"model": MODEL, "prompt": prompt, "max_tokens": 200, "temperature": 0.0,
            "ignore_eos": True, "stop": "<|ernie:im_end|>"}
    b = requests.post(f"{BASE}/v1/completions", json=body, timeout=600).json()
    raw = b["choices"][0]["text"] if "choices" in b else str(b)[:120]
    print(f"\n>>> {q}")
    print("--- trimmed ---")
    print(trim(raw)[:400] or "(empty)")
