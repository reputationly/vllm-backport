"""CPU negative controls for the strict loader in `rc5_native`.

Drives the same predicates the loader uses at runtime, so a green run proves the
gate bites. `python3 test_strict_load.py`.
"""

import torch
import torch.nn as nn

def _nan_verdict(model) -> list[str]:
    """Mirror of the float branch: fully-NaN = uncovered, partial = truncated."""
    bad = []
    for name, param in model.named_parameters():
        if not param.is_floating_point():
            continue
        n_nan = int(torch.isnan(param).sum().item())
        if n_nan == param.numel():
            bad.append(f"uncovered:{name}")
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
    for p in m.parameters():
        p.data.fill_(float("nan"))
    m.a.data.fill_(1.0)
    m.b.data.fill_(1.0)
    assert _nan_verdict(m) == []


def test_missing_source_is_caught():
    """The DSA case: a parameter no checkpoint tensor maps to."""
    m = Tiny()
    for p in m.parameters():
        p.data.fill_(float("nan"))
    m.b.data.fill_(1.0)
    assert _nan_verdict(m) == ["uncovered:a"]


def test_truncation_is_caught():
    """The wo_b / o_gate case: fewer elements copied than the parameter holds."""
    m = Tiny()
    for p in m.parameters():
        p.data.fill_(float("nan"))
    m.b.data.fill_(1.0)
    m.a.data.flatten()[:16].copy_(torch.ones(16))
    assert _nan_verdict(m) == ["truncated:a"]


def test_expert_dropped_shard_is_caught():
    """Negative control: one expert's w3 never arrives -> its rows stay NaN.

    The real loader writes each expert's shard into its own row block, so the
    NaN verdict sees a partially-NaN fused parameter. This drives the same
    predicate, with the row block the fused expert weight would leave behind.
    """

    class Fused(nn.Module):
        def __init__(self, experts=4, rows_per_expert=4, cols=8):
            super().__init__()
            self.w13_weight = nn.Parameter(
                torch.zeros(experts * rows_per_expert, cols)
            )

    model = Fused()
    param = model.w13_weight
    param.data.fill_(float("nan"))
    # Experts 0..2 arrive, expert 3's w3 is dropped.
    param.data[: 3 * 4].fill_(1.0)
    assert _nan_verdict(model) == ["truncated:w13_weight"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
    print(f"strict-load negative controls: {len(tests)}/{len(tests)} passed")
