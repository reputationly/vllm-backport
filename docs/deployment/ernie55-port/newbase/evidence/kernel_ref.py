"""fp32 reference for the sparse-MLA kernel step of ERNIE-5.5's DSA layer.

Consumes `kernel.pt` written by `rc5_native`'s `ERNIE_DUMP_LAYER7` hook and
recomputes the kernel contract:

    scores = (q . kv_rows[topk]) * scale        # q/rows are 576 = 512 latent + 64 rope
    denom  = sum_j exp(scores_j) + exp(sink)
    out    = sum_j exp(scores_j) * V_j / denom  # V = first 512 lanes of the row

`topk < 0` is padding. A row with no valid index returns 0.
"""

from __future__ import annotations

import argparse

import torch

DV = 512  # value lanes inside the 576-wide row


def reference(
    q: torch.Tensor,
    kv_rows: torch.Tensor,
    topk: torch.Tensor,
    sinks: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """q [T,H,576] fp32, kv_rows [S,576], topk [T,topk] int32 -> [T,H,512]."""
    q = q.float()
    gathered = kv_rows[topk.clamp(min=0).reshape(-1)].reshape(*topk.shape, kv_rows.shape[-1])
    gathered = gathered.float()
    valid = (topk >= 0).unsqueeze(1)  # [T,1,topk]

    scores = torch.einsum("thd,tkd->thk", q, gathered) * scale
    scores = scores.masked_fill(~valid, float("-inf"))
    peak = scores.max(dim=-1, keepdim=True).values
    weights = torch.exp(scores - peak)
    denom = weights.sum(dim=-1)
    if sinks is not None:
        denom = denom + torch.exp(sinks.float() - peak.squeeze(-1))
    out = torch.einsum("thk,tkd->thd", weights, gathered[..., :DV]) / denom.unsqueeze(-1)
    # `valid` is [T, 1, topk]; collapse the (broadcast) head axis but keep it as
    # [T, 1] so the mask broadcasts against [T, H, DV].
    has_valid = valid.any(dim=-1)  # [T, 1]
    return torch.where(has_valid.unsqueeze(-1), out, torch.zeros_like(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="/tmp/dump7/kernel.pt")
    ap.add_argument("--no-sink", action="store_true")
    args = ap.parse_args()

    d = torch.load(args.dump, map_location="cpu")
    q, topk, sinks, scale = d["q"], d["topk"], d["sinks"], d["scale"]
    if "kv_num_rows" in d:
        # A dump whose selection reaches past the flat view is unusable: it means
        # the recorded view and the kernel's view used different block strides.
        bad = d["topk_max"] >= d["kv_num_rows"]
        print(f"view check: num_rows={d['kv_num_rows']} topk range="
              f"[{d['topk_min']}, {d['topk_max']}] -> {'BROKEN' if bad else 'ok'}")
    kv_rows = d.get("kv_rows")
    if kv_rows is None:
        # New dump form: only the touched rows plus their slot ids.
        idx = d["kv_unique_idx"]
        remap = torch.full((int(idx.max()) + 1,), -1, dtype=torch.long)
        remap[idx] = torch.arange(idx.numel())
        keep = topk >= 0
        topk = torch.where(keep, remap[topk.clamp(min=0)], torch.full_like(topk, -1))
        kv_rows = d["kv_unique"]
    out = d["out"].float()
    print(f"q{tuple(q.shape)} kv_rows{tuple(kv_rows.shape)} topk{tuple(topk.shape)} "
          f"sinks={None if sinks is None else tuple(sinks.shape)} scale={scale:.6g}")
    print(f"valid indices per token: {float((topk >= 0).float().mean()):.3f}")

    if args.no_sink:
        sinks = None
    ref = reference(q, kv_rows, topk, sinks, scale)
    err = (ref - out).abs()
    rel = err.max().item() / max(out.abs().max().item(), 1e-6)
    cos = torch.nn.functional.cosine_similarity(
        ref.flatten(), out.flatten(), dim=0
    ).item()
    per_tok = torch.nn.functional.cosine_similarity(
        ref.reshape(ref.shape[0], -1), out.reshape(out.shape[0], -1), dim=1
    )
    print(f"cos(overall)={cos:.6f}  cos(per-token) min={per_tok.min().item():.6f} "
          f"mean={per_tok.mean().item():.6f}")
    print(f"max|diff|={err.max().item():.3e}  mean|diff|={err.mean().item():.3e}  "
          f"rel_max={rel:.3e}  out_max={out.abs().max().item():.3f}")

    # The dump's `out` is bf16, so compare against a bf16-rounded reference too:
    # if the gap collapses, the remaining difference is rounding, not math.
    ref_bf16 = ref.to(torch.bfloat16).float()
    err_bf16 = (ref_bf16 - out).abs()
    print(f"after bf16 rounding: max|diff|={err_bf16.max().item():.3e} "
          f"mean|diff|={err_bf16.mean().item():.3e}")

    # Express the gap in bf16 ULPs: `out` itself is a bf16 tensor, so sub-ULP
    # agreement means the only difference is representation, not arithmetic.
    # bf16 has 8 explicit mantissa bits; floor the step so exact zeros (masked or
    # empty rows) do not divide by a subnormal.
    ulp = torch.clamp(out.abs(), min=1e-3) * (2.0**-8)
    in_ulp = (ref_bf16 - out).abs() / ulp
    print(f"in ULPs of the bf16 output: max={in_ulp.max().item():.2f} "
          f"mean={in_ulp.mean().item():.3f} frac>0.5ULP={(in_ulp > 0.5).float().mean().item():.4f}")

    # Locate the disagreement: report it only over elements of meaningful
    # magnitude, since near-zero elements have a tiny ULP by construction.
    big = out.abs() > 0.5
    if big.any():
        print(f"|out|>0.5 ({int(big.sum())} elems): max|diff|={(ref_bf16 - out)[big].abs().max().item():.3e} "
              f"max_ulp={in_ulp[big].max().item():.2f} mean_ulp={in_ulp[big].mean().item():.2f}")
    zeros = int((out == 0).sum())
    print(f"exact zeros in out: {zeros} / {out.numel()} "
          f"({zeros / out.numel():.3f}), ref zeros: {int((ref_bf16 == 0).sum())}")

    no_sink = reference(q, kv_rows, topk, None, scale)
    print(f"sink effect: max|with-without|={(ref - no_sink).abs().max().item():.3e} "
          f"mean={ (ref - no_sink).abs().mean().item():.3e}")
    print(f"deployed-vs-no-sink: max|diff|={(out - no_sink).abs().max().item():.3e} "
          f"(large => the shipped kernel really applies the sink)")
    if sinks is not None:
        neg = reference(q, kv_rows, topk, torch.full_like(sinks, float("-inf")), scale)
        print(f"sink=-inf equals no-sink: {torch.allclose(neg, no_sink, atol=0, rtol=0)}")


if __name__ == "__main__":
    main()
