"""Negative-control check at the output level.

`kernel_ref.py` feeds the *dumped* top-k back into the reference, so it validates
the kernel math but is blind to a wrong selection (both sides use the same bad
indices). This script builds the reference from the **baseline** selection and
compares it against a faulted run's output: a broken selection must show up here.
"""

from __future__ import annotations

import argparse

import torch

DV = 512


def reference(q, kv_rows, topk, sinks, scale):
    gathered = kv_rows[topk.clamp(min=0).reshape(-1)].reshape(*topk.shape, kv_rows.shape[-1]).float()
    valid = (topk >= 0).unsqueeze(1)
    scores = torch.einsum("thd,tkd->thk", q.float(), gathered) * scale
    scores = scores.masked_fill(~valid, float("-inf"))
    peak = scores.max(dim=-1, keepdim=True).values
    weights = torch.exp(scores - peak)
    denom = weights.sum(dim=-1)
    if sinks is not None:
        denom = denom + torch.exp(sinks.float() - peak.squeeze(-1))
    out = torch.einsum("thk,tkd->thd", weights, gathered[..., :DV]) / denom.unsqueeze(-1)
    return torch.where(valid.any(dim=-1).unsqueeze(-1), out, torch.zeros_like(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cases", nargs="+", required=True)
    args = ap.parse_args()

    base = torch.load(args.base, map_location="cpu")
    if "kv_rows" not in base:
        idx = base["kv_unique_idx"]
        remap = torch.full((int(idx.max()) + 1,), -1, dtype=torch.long)
        remap[idx] = torch.arange(idx.numel())
        base["topk"] = torch.where(base["topk"] >= 0, remap[base["topk"].clamp(min=0)],
                                   torch.full_like(base["topk"], -1))
        base["kv_rows"] = base["kv_unique"]
    ref = reference(base["q"], base["kv_rows"], base["topk"], base["sinks"], base["scale"])
    per_tok_base = torch.nn.functional.cosine_similarity(
        ref.reshape(ref.shape[0], -1), base["out"].float().reshape(base["out"].shape[0], -1), dim=1
    )
    print(f"baseline self-check: cos per-token min={per_tok_base.min():.6f}")

    for path in args.cases:
        d = torch.load(path, map_location="cpu")
        out = d["out"].float()
        per_tok = torch.nn.functional.cosine_similarity(
            ref.reshape(ref.shape[0], -1), out.reshape(out.shape[0], -1), dim=1
        )
        name = path.split("k_")[-1].replace(".pt", "")
        print(f"{name:14s} vs reference-from-baseline-selection: "
              f"cos min={per_tok.min():.6f} mean={per_tok.mean():.6f} "
              f"gate(>=0.999)={'PASS' if per_tok.min() >= 0.999 else 'FAIL'}")


if __name__ == "__main__":
    main()
