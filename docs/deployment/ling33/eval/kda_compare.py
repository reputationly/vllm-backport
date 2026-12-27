#!/usr/bin/env python3
"""Fixed-seed A100 chunk_kda output checksums for before/after equivalence."""
import hashlib

import torch
import torch.nn.functional as F

from vllm.third_party.flash_linear_attention.ops.kda import chunk_kda


def digest(x):
    raw = x.contiguous().cpu().view(torch.int16).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()

for T in (30, 512, 1000):
    torch.manual_seed(42)
    B = 1
    H = 16
    D = 128
    dev = "cuda"
    dtype = torch.bfloat16
    q = torch.rand(B, T, H, D, dtype=dtype, device=dev)
    k = torch.rand(B, T, H, D, dtype=dtype, device=dev)
    v = torch.rand(B, T, H, D, dtype=dtype, device=dev)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float32, device=dev)).to(dtype)
    beta = torch.rand(B, T, H, dtype=torch.float32, device=dev).sigmoid()
    h0 = (
        torch.zeros(B, H, D, D, dtype=torch.float32, device=dev)
        .transpose(-1, -2)
        .contiguous()
    )
    cu = torch.tensor([0, T], dtype=torch.long, device=dev)
    o, ht = chunk_kda(
        q=q.clone(), k=k.clone(), v=v.clone(), g=g.clone(), beta=beta.clone(),
        initial_state=h0.clone(), output_final_state=True,
        use_qk_l2norm_in_kernel=True, cu_seqlens=cu,
    )
    torch.cuda.synchronize()
    print(f"T={T} o={digest(o)} ht={digest(ht)}", flush=True)
