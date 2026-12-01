"""Does ERNIE keep multi-turn state? Test via chat endpoint and via rendered completions."""
import json, re, requests
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

CHAT = "http://127.0.0.1:19050"
MODEL = "/models/Models/ERNIE-5.5-Flash-Base-BF16"
TPL = open("/tmp/ernie55_official.jinja").read()
tok = PreTrainedTokenizerFast(
    tokenizer_object=Tokenizer.from_file("/w4a16/tok_fixed/tokenizer.json"),
    eos_token="<|ERNIE_MASK|>", pad_token="<|ERNIE_PAD|>", chat_template=TPL)

def via_chat(msgs, max_tokens=160):
    b = requests.post(f"{CHAT}/v1/chat/completions", json={
        "model": MODEL, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0}, timeout=300).json()
    if "choices" not in b:
        return "[ERR] " + str(b)[:120]
    return (b["choices"][0]["message"].get("content") or "").strip()

def via_comp(msgs, max_tokens=160):
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    b = requests.post(f"{CHAT}/v1/completions", json={
        "model": MODEL, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
        "ignore_eos": True, "stop": "<|ernie:im_end|>"}, timeout=300).json()
    if "choices" not in b:
        return "[ERR] " + str(b)[:120]
    t = b["choices"][0]["text"].split("<|ernie:im_end|>")[0].split("<|ERNIE_MASK|>")[0]
    return re.split(r"\n\s*\n", t.strip())[0].strip()

# 场景：需要跨轮记忆
S1 = [
    {"role": "user", "content": "I have 3 cats and each cat has 4 legs."},
    {"role": "assistant", "content": "Noted: 3 cats, 4 legs each."},
    {"role": "user", "content": "How many legs do they have in total? Number only."},
]
S2 = [
    {"role": "user", "content": "My name is Xiaoming and my favourite number is 9."},
    {"role": "assistant", "content": "Nice to meet you, Xiaoming."},
    {"role": "user", "content": "What is my name and what is my favourite number multiplied by 3?"},
]
S3 = [
    {"role": "user", "content": "The price of one ticket is 40 yuan."},
    {"role": "assistant", "content": "OK, one ticket is 40 yuan."},
    {"role": "user", "content": "Actually the price went up by 25%. How much is one ticket now? Number only."},
]
for name, msgs in (("cats-legs", S1), ("name+num", S2), ("price+25%", S3)):
    print(f"\n>>> [{name}] 末轮问题: {msgs[-1]['content']}")
    print("  chat模式:", repr(via_chat(msgs)[:120]))
    print("  comp模式:", repr(via_comp(msgs)[:120]))
