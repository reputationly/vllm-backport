"""Bisect the indexer reference mismatch stage by stage.

Compares the recorded internals (`indexer_stages.pt`) against an fp32 recompute of
each step, so a single divergent tensor identifies the wrong formula instead of
leaving "Jaccard is 0.52" unexplained.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

LAYER = 7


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


def rms_norm(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def cmp(name, ref, got):
    ref = ref.float()
    got = got.float().reshape(ref.shape)
    err = (ref - got).abs()
    scale = got.abs().max().clamp(min=1e-6)
    cos = torch.nn.functional.cosine_similarity(ref.flatten(), got.flatten(), dim=0)
    print(f"{name:22s} shape={tuple(got.shape)} max|d|={err.max():.3e} "
          f"mean|d|={err.mean():.3e} rel={(err.max()/scale):.3e} cos={cos:.6f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="/tmp/dump_lc")
    ap.add_argument("--models", default="/root/Models")
    args = ap.parse_args()
    dump = Path(args.dump)

    layer = torch.load(dump / "layer7.pt", map_location="cpu")
    st = torch.load(dump / "indexer_stages.pt", map_location="cpu")
    hidden = layer["hidden_states"]
    T = hidden.shape[0]
    print(f"T={T}  recorded stages: {sorted(st.keys())}")

    w = ckpt(Path(args.models))
    W_qkv = torch.cat([w["self_attn.q_a_proj.weight"], w["self_attn.kv_a_proj_with_mqa.weight"]], 0)
    proj = hidden @ W_qkv.t()
    q_c = rms_norm(proj[:, :1024], w["self_attn.q_a_layernorm.weight"])
    Wq = w["self_attn.core_attention.indexer.wq_b.weight"]
    Wkb = torch.cat([
        w["self_attn.core_attention.indexer.wk.weight"],
        w["self_attn.core_attention.indexer.weights_proj.weight"]], 0)
    kn = w["self_attn.core_attention.indexer.k_norm.weight"]
    kb = w["self_attn.core_attention.indexer.k_norm.bias"]

    if "wq_b_out" in st:
        cmp("wq_b_out", q_c @ Wq.t(), st["wq_b_out"])
    kw = hidden @ Wkb.t()
    if "wk_weights_out" in st:
        cmp("wk_weights_out", kw, st["wk_weights_out"])
    if "k_norm_out" in st:
        k_raw = kw[:, :128]
        mu, var = k_raw.mean(-1, keepdim=True), k_raw.var(-1, unbiased=False, keepdim=True)
        cmp("k_norm_out", (k_raw - mu) / torch.sqrt(var + 1e-6) * kn + kb, st["k_norm_out"])

    if "rope_q_in" in st and "rope_q_out" in st:
        q_pe, pos = st["rope_q_in"], st["rope_positions"].long()
        dim = q_pe.shape[-1]
        base, factor, beta_fast, beta_slow, orig_max = 8e6, 16.0, 32.0, 1.0, 65536.0
        i = torch.arange(0, dim, 2, dtype=torch.float32)
        inv_plain = 1.0 / (base ** (i / dim))

        def correction(num_rot: float) -> float:
            import math
            return dim * math.log(orig_max / (num_rot * 2 * math.pi)) / (2 * math.log(base))

        lo_f, hi_f = correction(beta_fast), correction(beta_slow)
        lo, hi = min(lo_f, hi_f), max(lo_f, hi_f)

        def ramp_of(lo_, hi_):
            return ((i - lo_) / max(hi_ - lo_, 1e-9)).clamp(0, 1)

        variants = {
            "plain": inv_plain,
            "yarn_a (inv/f*(1-r)+inv*r)": inv_plain / factor * (1 - ramp_of(lo, hi))
            + inv_plain * ramp_of(lo, hi),
            "yarn_b (inv*r+inv/f*(1-r))": inv_plain * ramp_of(lo, hi)
            + inv_plain / factor * (1 - ramp_of(lo, hi)),
        }
        for name, inv in variants.items():
            ang = pos.float()[:, None] * inv[None, :]
            cos, sin = ang.cos(), ang.sin()
            x1, x2 = q_pe[..., 0::2], q_pe[..., 1::2]
            out = torch.empty_like(q_pe)
            out[..., 0::2] = x1 * cos[:, None, :] - x2 * sin[:, None, :]
            out[..., 1::2] = x2 * cos[:, None, :] + x1 * sin[:, None, :]
            cmp(f"rope_q {name}", out, st["rope_q_out"])
        print(f"correction: beta_fast->{lo_f:.2f}, beta_slow->{hi_f:.2f}")

        # Sweep the plausible conventions to see which one the module actually uses.
        def apply(inv, pairing):
            ang = pos.float()[:, None] * inv[None, :]
            cos, sin = ang.cos(), ang.sin()
            if pairing == "neox":
                x1, x2 = q_pe[..., 0::2], q_pe[..., 1::2]
                out = torch.empty_like(q_pe)
                out[..., 0::2] = x1 * cos[:, None, :] - x2 * sin[:, None, :]
                out[..., 1::2] = x2 * cos[:, None, :] + x1 * sin[:, None, :]
            else:
                h = dim // 2
                x1, x2 = q_pe[..., :h], q_pe[..., h:]
                out = torch.cat([x1 * cos[:, None, :] - x2 * sin[:, None, :],
                                 x2 * cos[:, None, :] + x1 * sin[:, None, :]], dim=-1)
            return out

        best = []
        for theta in (1e6, 5e6, 8e6, 1e7):
            base_inv = 1.0 / (theta ** (i / dim))
            for pairing in ("neox", "split"):
                for label, inv in (("plain", base_inv), ("yarn", None)):
                    if label == "yarn":
                        # YaRN relative to this theta
                        import math
                        lo_ = min(dim * math.log(orig_max / (beta_fast * 2 * math.pi)) / (2 * math.log(theta)),
                                  dim * math.log(orig_max / (beta_slow * 2 * math.pi)) / (2 * math.log(theta)))
                        hi_ = max(dim * math.log(orig_max / (beta_fast * 2 * math.pi)) / (2 * math.log(theta)),
                                  dim * math.log(orig_max / (beta_slow * 2 * math.pi)) / (2 * math.log(theta)))
                        r = ((i - lo_) / max(hi_ - lo_, 1e-9)).clamp(0, 1)
                        inv = base_inv / factor * (1 - r) + base_inv * r
                    out = apply(inv, pairing)
                    cos = torch.nn.functional.cosine_similarity(
                        out.flatten(), st["rope_q_out"].flatten(), dim=0).item()
                    best.append((cos, theta, pairing, label))
        best.sort(reverse=True)
        print("rope sweep (best 5):")
        for cos, theta, pairing, label in best[:5]:
            print(f"  cos={cos:.6f} theta={theta:.3g} pairing={pairing} {label}")

    if "hadamard_in_3d" in st and "rope_q_out" in st:
        h_in = st["hadamard_in_3d"]
        print(f"hadamard_in_3d={tuple(h_in.shape)}  rope_q_out={tuple(st['rope_q_out'].shape)}")
        nope = h_in.shape[-1] - 64
        # q is [rope | nope]; the first 64 lanes must be the roped part.
        cmp("hadamard_in[:64] vs rope", st["rope_q_out"], h_in[..., :64])
        print(f"rest lanes (nope) max={h_in[..., 64:].abs().max():.4f} shape={tuple(h_in[...,64:].shape)}")
    for key in ("fp8_vals", "fp8_scales"):
        if key in st:
            print(f"{key}: shape={tuple(st[key].shape)}")

    print("\nrecorded keys and shapes:")
    for k, v in st.items():
        print(f"  {k:20s} {tuple(v.shape)}")


if __name__ == "__main__":
    main()
