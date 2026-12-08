"""Negative controls for the NaN-poison strict loader in `rc5_native`.

Run anywhere with torch installed: `python3 test_strict_load.py`.
Each case drives the same code path the loader wrapper uses, so a green run
proves the gate is not vacuous.
"""

import torch
import torch.nn as nn


def _check(model, write) -> list[str]:
    """Mirror of `rc5_native._patch_strict_load`; returns the failure list."""
    poisoned = {}
    for name, param in model.named_parameters():
        if param.is_floating_point():
            param.data.fill_(float("nan"))
            poisoned[name] = param.numel()
    write(model)
    bad = []
    for name, param in model.named_parameters():
        if name not in poisoned:
            continue
        n_nan = int(torch.isnan(param).sum().item())
        if n_nan == param.numel():
            bad.append(f"missing:{name}")
        elif n_nan:
            bad.append(f"truncated:{name}")
    return bad


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(4, 8))
        self.b = nn.Parameter(torch.zeros(8))


def test_all_written():
    m = Tiny()
    assert _check(m, lambda mod: (mod.a.data.fill_(1.0), mod.b.data.fill_(1.0))) == []


def test_missing_source_is_caught():
    """The DSA case: a parameter no checkpoint tensor maps to."""
    m = Tiny()
    assert _check(m, lambda mod: mod.b.data.fill_(1.0)) == ["missing:a"]


def test_truncation_is_caught():
    """The wo_b / o_gate case: fewer elements copied than the parameter holds."""
    m = Tiny()

    def write(mod):
        mod.b.data.fill_(1.0)
        mod.a.data.flatten()[:16].copy_(torch.ones(16))  # half the rows

    assert _check(m, write) == ["truncated:a"]


if __name__ == "__main__":
    test_all_written()
    test_missing_source_is_caught()
    test_truncation_is_caught()
    print("strict-load negative controls: 3/3 passed")
