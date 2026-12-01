"""Delegate CausalLM.load_weights to the plugin loader (exact-string patch)."""
import sys

path = "/usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/model.py"
src = open(path).read()

OLD = """    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
"""
NEW = """    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # ernie55 patch: the plugin loader understands packed (compressed-tensors)
        # MoE tensors; AutoWeightsLoader silently drops them, leaving zeros.
        mapped = ((self.hf_to_vllm_mapper._map_name(n) or n, w) for n, w in weights)
        return self.model.load_weights(mapped)
"""

n = src.count(OLD)
print("anchor occurrences:", n)
if n != 1:
    print("EXPECTED EXACTLY 1 -> abort")
    sys.exit(1)
open(path, "w").write(src.replace(OLD, NEW, 1))
print("patched: delegate to plugin loader")
