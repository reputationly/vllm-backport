"""Replace the bogus MASK prefix in the tokenizer template with the real BOS token."""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "/w4a16/full43/tokenizer.json"
t = json.load(open(path))
pp = t.get("post_processor") or {}
st = pp.get("special_tokens") or {}


def fix(seq):
    out = []
    for item in seq:
        tok = (item.get("SpecialToken") or {}).get("id") if isinstance(item, dict) else None
        if tok == "<|ERNIE_MASK|>":
            out.append({"SpecialToken": {"id": "<|ERNIE_BEGIN|>", "type_id": 0}})
        else:
            out.append(item)
    return out


if pp.get("type") == "TemplateProcessing":
    pp["single"] = fix(pp["single"])
    pp["pair"] = fix(pp["pair"])
    pp["special_tokens"] = {
        k: v for k, v in st.items() if k != "<|ERNIE_MASK|>"
    } | {"<|ERNIE_BEGIN|>": {"id": "<|ERNIE_BEGIN|>", "ids": [1], "tokens": ["<|ERNIE_BEGIN|>"]}}
    t["post_processor"] = pp
    json.dump(t, open(path, "w"))
    print("patched template ->", json.dumps(pp["single"]))
else:
    print("no TemplateProcessing post_processor; nothing done")
