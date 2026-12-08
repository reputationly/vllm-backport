"""Long-context M3: compare vLLM's indexer top-k against an fp32 reference.

The earlier short-context check was vacuous: with T=256 and topk=2048 every
candidate is selected. This one runs on a >=4K capture, where tokens older than
the sliding window exceed 2048, so the selection is a real choice.

Usage (inside the container with the dump and the checkpoint):
    python3 longctx_indexer.py --dump /tmp/dump_lc/layer7.pt --models /root/Models
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

LAYER = 7
HEAD_DIM = 128
N_HEAD = 64
ROPE_DIM = 64
TOPK = 2048
WINDOW = 128


def ckpt(models: Path, layer: int = LAYER) -> dict[str, torch.Tensor]:
    root = models / "ERNIE-5.5-Slice8"
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in index if k.startswith(f"model.layers.{layer}.") and ".experts." not in k]
    out, cache = {}, {}
    for k in keys:
        shard = index[k]
        if shard not in cache:
            cache[shard] = safe_open(root / shard, framework="pt")
        out[k[len(f"model.layers.{layer}.") :]] = cache[shard].get_tensor(k).float()
    return out


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def split_rope(t: torch.Tensor, positions: torch.Tensor, theta: float = 8e6) -> torch.Tensor:
    """Half-split pairing with plain theta.

    Verified against the module's own recording: cos = 1.0 (the indexer calls
    `get_rope(..., is_neox_style=True)` but the transform it applies is the
    half-split one, unlike the main attention path which is interleaved).
    """
    dim = t.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=t.device) / dim))
    ang = positions.float()[:, None] * inv[None, :]
    cos, sin = ang.cos(), ang.sin()
    h = dim // 2
    x1, x2 = t[..., :h], t[..., h:]
    return torch.cat(
        [x1 * cos[:, None, :] - x2 * sin[:, None, :],
         x2 * cos[:, None, :] + x1 * sin[:, None, :]], dim=-1
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="/tmp/dump_lc/layer7.pt")
    ap.add_argument("--models", default="/root/Models")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quantized", action="store_true",
                    help="simulate the deployed FP8 ue8m0 + Hadamard path instead of fp32")
    ap.add_argument("--candidate-mode", default="all", choices=("all", "window"),
                    help="'window' excludes the sliding window; 'all' scores every "
                         "position before t (the indexer runs before merge_swa_topk)")
    args = ap.parse_args()

    d = torch.load(args.dump, map_location="cpu")
    hidden = d["hidden_states"].to(args.device).float()
    positions = d["positions"].to(args.device).long()
    raw = d["indexer_raw"]
    merged = d["topk"]
    T = hidden.shape[0]
    print(f"capture: T={T}  indexer_raw={tuple(raw.shape)}  merged={tuple(merged.shape)}")

    # Sanity: the merged buffer must contain the recent window, which also proves
    # that slot ids behave like positions for this single-request prefill.
    t_probe = T - 1
    merged_row = set(int(x) for x in merged[t_probe] if int(x) >= 0)
    window_hits = len(merged_row & set(range(t_probe - WINDOW, t_probe)))
    print(f"slot==position check: window hits for token {t_probe} = {window_hits}/{WINDOW}")

    w = ckpt(Path(args.models))
    W_qkv = torch.cat([w["self_attn.q_a_proj.weight"], w["self_attn.kv_a_proj_with_mqa.weight"]], 0)
    W_qkv = W_qkv.to(args.device)
    Wkb = torch.cat(
        [w["self_attn.core_attention.indexer.wk.weight"],
         w["self_attn.core_attention.indexer.weights_proj.weight"]], 0
    ).to(args.device)
    Wq = w["self_attn.core_attention.indexer.wq_b.weight"].to(args.device)
    kn = w["self_attn.core_attention.indexer.k_norm.weight"].to(args.device)
    kb = w["self_attn.core_attention.indexer.k_norm.bias"].to(args.device)

    proj = hidden @ W_qkv.t()
    q_c = rms_norm(proj[:, :1024], w["self_attn.q_a_layernorm.weight"].to(args.device))
    q = (q_c @ Wq.t()).view(T, N_HEAD, HEAD_DIM)
    kw = hidden @ Wkb.t()
    k_raw, weights = kw[:, :HEAD_DIM], kw[:, HEAD_DIM:]
    mu = k_raw.mean(-1, keepdim=True)
    var = k_raw.var(-1, unbiased=False, keepdim=True)
    k = (k_raw - mu) / torch.sqrt(var + 1e-6) * kn + kb

    q = torch.cat([split_rope(q[..., :ROPE_DIM], positions), q[..., ROPE_DIM:]], -1)
    k = torch.cat([split_rope(k[:, None, :ROPE_DIM], positions)[:, 0], k[:, ROPE_DIM:]], -1)

    if args.quantized:
        # Mirror the deployed path: Hadamard on both sides (orthonormal, so the
        # fp32 logits are unchanged), then per-token-group-128 ue8m0 FP8 on q and
        # k; q stays raw fp8 with its scale folded into the per-head weights,
        # exactly as the plugin does.
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            per_token_group_quant_fp8,
        )
        from vllm_ernie.models.ernie5_5.nvidia.attention import hadamard_rows

        # hadacore only takes bf16/fp16
        q_h = hadamard_rows(q.reshape(-1, HEAD_DIM).to(torch.bfloat16))
        k_h = hadamard_rows(k.to(torch.bfloat16))
        q8, qs = per_token_group_quant_fp8(q_h, HEAD_DIM, column_major_scales=False,
                                           use_ue8m0=True)
        k8, ks = per_token_group_quant_fp8(k_h, HEAD_DIM, column_major_scales=False,
                                           use_ue8m0=True)
        q_vals = q8.to(torch.float32).view(T, N_HEAD, HEAD_DIM)
        k_vals = k8.to(torch.float32) * ks.to(torch.float32).repeat_interleave(HEAD_DIM, -1)
        weights = weights * qs.to(torch.float32).view(T, N_HEAD) * (HEAD_DIM ** -0.5) * (N_HEAD ** -0.5)
        logits = torch.zeros(T, T, device=args.device, dtype=torch.float32)
        for h in range(N_HEAD):
            logits += torch.einsum("td,sd->ts", q_vals[:, h, :], k_vals) * weights[:, h].unsqueeze(1)
        for t in range(T):
            pass
    # logits[t, s] = sum_h weights[t, h] * (q[t, h] . k[s])
    if not args.quantized:
        logits = torch.zeros(T, T, device=args.device, dtype=torch.float32)
        for h in range(N_HEAD):
            logits += torch.einsum("td,sd->ts", q[:, h, :], k) * weights[:, h].unsqueeze(1)

    jaccards, checked = [], 0
    step = max(1, (T - WINDOW - TOPK) // 64)
    for t in range(WINDOW + TOPK, T, step):
        hi = t - WINDOW + 1 if args.candidate_mode == "window" else t
        if hi <= TOPK:
            continue
        ref_top = torch.topk(logits[t, :hi], k=TOPK).indices
        got = raw[t][raw[t] >= 0]
        got = got[got < hi]
        if got.numel() == 0:
            continue
        inter = torch.isin(ref_top, got.to(ref_top.device)).sum().item()
        union = torch.unique(torch.cat([ref_top, got.to(ref_top.device)])).numel()
        jaccards.append(inter / max(union, 1))
        checked += 1
    # Diagnose the disagreements: if they sit just past the cut-off, the two
    # selections are equivalent up to boundary noise rather than systematically
    # different.
    t_diag = T - 1
    hi = t_diag - WINDOW + 1 if args.candidate_mode == "window" else t_diag
    order = torch.argsort(logits[t_diag, :hi], descending=True)
    rank_of = torch.empty(hi, dtype=torch.long, device=order.device)
    rank_of[order] = torch.arange(hi, device=order.device)
    got = raw[t_diag][raw[t_diag] >= 0]
    got = got[got < hi].to(order.device)
    ref_top = order[:TOPK]
    only_got = torch.tensor(sorted(set(got.tolist()) - set(ref_top.tolist())), device=order.device)
    if only_got.numel():
        ranks = rank_of[only_got].float()
        print(f"disagreement ranks (vLLM-only picks): n={only_got.numel()} "
              f"mean_rank={ranks.mean():.0f} p90={ranks.quantile(0.9):.0f} max={ranks.max():.0f} "
              f"(cut-off={TOPK})")
    j = torch.tensor(jaccards, dtype=torch.float32)
    print(f"tokens compared={checked} (candidates>{TOPK})  "
          f"Jaccard mean={j.mean().item():.4f} min={j.min().item():.4f} p10={j.quantile(0.1).item():.4f}")


if __name__ == "__main__":
    main()
