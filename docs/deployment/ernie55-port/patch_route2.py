"""Force the plugin loader for all checkpoints (packed MoE aware)."""
import re

path = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/model.py"
src = open(path).read()

if "ernie55 patch: always use the plugin loader" in src:
    print("already forced")
    raise SystemExit(0)

pat = re.compile(
    r"(    def load_weights\(self, weights: Iterable\[tuple\[str, torch\.Tensor\]\]\) -> set\[str\]:\n)"
    r"(?:.*?\n)*?"
    r"(        loader = AutoWeightsLoader\(self\)\n        return loader\.load_weights\(weights, mapper=self\.hf_to_vllm_mapper\)\n)",
    re.S,
)
m = pat.search(src)
if not m:
    print("ANCHOR NOT FOUND")
    raise SystemExit(1)

new = (
    "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n"
    "        # ernie55 patch: always use the plugin loader; it understands packed\n"
    "        # (compressed-tensors) MoE tensors, AutoWeightsLoader does not.\n"
    "        mapped = ((self.hf_to_vllm_mapper._map_name(n) or n, w) for n, w in weights)\n"
    "        return self.model.load_weights(mapped)\n"
)
src = src[: m.start()] + new + src[m.end():]
open(path, "w").write(src)
print("forced plugin loader")
