import json

from tokenizers import Tokenizer

t = Tokenizer.from_file("/w4a16/full43/tokenizer.json")
print("vocab:", t.get_vocab_size())
for s in ["Hello", "The capital of France is", "#!/usr/bin/env python3\nimport numpy as np", "中国的首都是"]:
    e = t.encode(s)
    print(repr(s[:28]), "->", e.ids[:12])
    print("   tokens:", e.tokens[:12])
cfg = json.load(open("/w4a16/full43/config.json"))
print("model vocab_size:", cfg.get("vocab_size"))
