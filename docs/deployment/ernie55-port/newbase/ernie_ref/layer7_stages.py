"""Compare every DSA-layer submodule against an fp32 computation from the checkpoint.

Reads `stage_*.pt` written by `rc5_native`'s `ERNIE_DUMP_LAYER7` hook and the
layer-7 weights from the checkpoint, then checks each stage independently so a
mismatch points at one operation instead of "the layer is wrong".

Run inside a container that mounts the checkpoint:
    python3 layer7_stages.py --dump /hostroot/dump7r --models /root/Models
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

LAYER = 7
TP = 4  # the dump came from a TP4 run: 16 local heads


def load_layer_weights(models: Path, layer: int = LAYER) -> dict[str, torch.Tensor]:
    root = models / "ERNIE-5.5-Slice8"
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    want = [k for k in index if k.startswith(f"model.layers.{layer}.") and ".experts." not in k]
    out: dict[str, torch.Tensor] = {}
    cache: dict[str, object] = {}
    for key in want:
        shard = index[key]
        handle = cache.get(shard)
        if handle is None:
            handle = safe_open(root / shard, framework="pt")
            cache[shard] = handle
        out[key[len(f"model.layers.{layer}.") :]] = handle.get_tensor(key).float()
    return out


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * w


def cmp_tp(name: str, ref_full: torch.Tensor, got: torch.Tensor, dim: int = 1) -> None:
    """The dump is one TP rank's shard; compare against every chunk and report
    the closest, which also tells us which rank produced the dump."""
    chunks = torch.chunk(ref_full, TP, dim=dim)
    best = None
    for rank, chunk in enumerate(chunks):
        if chunk.shape != got.shape:
            continue
        err = (chunk.float() - got.float()).abs()
        score = err.max().item()
        if best is None or score < best[0]:
            best = (score, rank, err)
    if best is None:
        print(f"{name:28s} SHAPE MISMATCH ref{tuple(ref_full.shape)} vs got{tuple(got.shape)}")
        return
    _, rank, err = best
    denom = got.abs().max().clamp(min=1e-6)
    print(
        f"{name:28s} shape={tuple(got.shape)} rank={rank} max|d|={err.max().item():.3e} "
        f"mean|d|={err.mean().item():.3e} rel={(err.max()/denom).item():.3e} "
        f"scale={got.abs().max().item():.3f}"
    )


def cmp(name: str, ref: torch.Tensor, got: torch.Tensor) -> None:
    a, b = ref.float(), got.float()
    err = (a - b).abs()
    denom = b.abs().max().clamp(min=1e-6)
    print(
        f"{name:28s} shape={tuple(b.shape)} max|d|={err.max().item():.3e} "
        f"mean|d|={err.mean().item():.3e} rel={(err.max()/denom).item():.3e} "
        f"scale={b.abs().max().item():.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="/hostroot/dump7r")
    ap.add_argument("--models", default="/root/Models")
    ap.add_argument("--tokens", type=int, default=32,
                    help="token count of the dumped sample to verify")
    args = ap.parse_args()
    dump = Path(args.dump)
    w = load_layer_weights(Path(args.models))
    print(f"layer {LAYER}: {len(w)} non-expert tensors loaded")

    T = args.tokens

    def st(n):
        return torch.load(dump / f"stage_{n}_T{T}.pt", map_location="cpu")

    print(f"verifying the T={T} sample")

    qkv = st("fused_qkv_a_proj")
    x = qkv["in"][0]
    proj = qkv["out"][0] if isinstance(qkv["out"], tuple) else qkv["out"]
    W_qkv = torch.cat(
        [w["self_attn.q_a_proj.weight"], w["self_attn.kv_a_proj_with_mqa.weight"]], dim=0
    )
    cmp("fused_qkv_a_proj", x @ W_qkv.t(), proj)

    q_c_raw = proj[:, :1024]
    ln = st("q_a_layernorm")
    q_c_ref = rms_norm(ln["in"][0], w["self_attn.q_a_layernorm.weight"],
                       eps=float(ln.get("eps", 1e-6)) if isinstance(ln, dict) else 1e-6)
    cmp("q_a_layernorm", q_c_ref, ln["out"])

    qb = st("q_b_proj")
    cmp_tp("q_b_proj", qb["in"][0] @ w["self_attn.q_b_proj.weight"].t(),
           qb["out"][0] if isinstance(qb["out"], tuple) else qb["out"])

    kv_ln = st("kv_a_layernorm")
    cmp("kv_a_layernorm", rms_norm(kv_ln["in"][0], w["self_attn.kv_a_layernorm.weight"], 1e-6),
        kv_ln["out"])

    gate = st("o_gate")
    cmp_tp("o_gate", gate["in"][0] @ w["self_attn.gate_proj.weight"].t(),
           gate["out"][0] if isinstance(gate["out"], tuple) else gate["out"])

    # vha mixes heads locally: compare against each rank's slice of U/V.
    vha = st("vha")
    o = vha["in"][0]
    best = None
    for rank in range(TP):
        rows = slice(rank * (64 // TP), (rank + 1) * (64 // TP))
        U = w["self_attn.vha_postmix_U"][rows]
        V = w["self_attn.vha_postmix_V"][rows]
        # m = I + V U^T, so out[t,h,:] = o[t,h,:] + sum_r V[h,r] * sum_g U[g,r] o[t,g,:].
        z = torch.einsum("thd,hr->trd", o, U)
        mix = torch.einsum("trd,hr->thd", z, V)
        err = ((o + mix) - vha["out"]).abs()
        if best is None or err.max().item() < best[0]:
            best = (err.max().item(), rank, err)
    _, rank, err = best
    print(f"{'vha':28s} shape={tuple(o.shape)} rank={rank} max|d|={err.max().item():.3e} "
          f"mean|d|={err.mean().item():.3e} scale={vha['out'].abs().max().item():.3f}")

    # wo_b is row-parallel: the weight is sharded on its input dim.
    wb = st("wo_b")
    z = wb["in"][0]
    best = None
    for rank in range(TP):
        cols = slice(rank * (16384 // TP), (rank + 1) * (16384 // TP))
        ref = z @ w["self_attn.o_proj.weight"][:, cols].t()
        err = (ref - wb["out"]).abs()
        if best is None or err.max().item() < best[0]:
            best = (err.max().item(), rank, err)
    _, rank, err = best
    print(f"{'wo_b':28s} shape={tuple(wb['out'].shape)} rank={rank} "
          f"max|d|={err.max().item():.3e} mean|d|={err.mean().item():.3e} "
          f"scale={wb['out'].abs().max().item():.3f}")


if __name__ == "__main__":
    main()
