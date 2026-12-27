# Optimization v2 step 4: repartition attempt rejected by capacity

Date: 2026-12-27. Step3 image commit9654fa0c53 (image
`arm64-sm80-v035-20261227-1226-9654fa0c`). The current valid partition is
`15,12,12,12,12,9`, with capacity1,838,345 tokens =1.75x 1M.

## Post-step3 per-stage profile

Fresh 953,709-token request on model214/test28: TTF **66.57 s** (14,327 tok/s).
Per-stage averages during prefill (6 nodes, 4 GPUs each; `step4_gpu_*`):

| PP | layers (GDN+sparse) | main GIL samples/30s | mean power W |
|---:|---|---:|---:|
| 0 | 15 (14+1) | 540 | 189.2 |
| 1 | 12 (10+2) | 399 | 186.3 |
| 2 | 12 (11+1) | 396 | 167.1 |
| 3 | 12 (10+2) | 430 | 185.1 |
| 4 | 12 (11+1) | 428 | 175.0 |
| 5 | 9 (7+2) | 362 | 160.5 |

PP0 is the new heaviest stage (15 layers, highest power and GIL work). All
stages report nvidia-smi utilization ~100%, so power/GIL samples and the
capacity test below were used rather than raw utilization. The 30s py-spy
profiles show the main worker threads on long-latency GPU launches; no
connector bottleneck remained after step2.

## Candidate partition (rejected before serving 1M)

A balance target `13,12,13,12,13,9` moved one GDN layer from PP0 to each of
PP2 and PP4 (DSpark capture layers55/63/71 stayed in PP4/PP5). On the same
pinned six nodes, the candidate failed startup in `kv_cache_planning.py`:

- PP2 model loading memory 29.23 -> **31.58 GiB**, Available KV 4.60 ->
  **2.24 GiB**.
- PP4 same: 29.23 -> **31.58 GiB**, Available KV 4.60 -> **2.24 GiB**.
- PP0 dropped 27.71 ->23.02 GiB and Available KV5.78 ->10.5 GiB.
- vLLM requires **2.52 GiB KV** for one 1M request on the enlarged stage, but
  only2.24 GiB is available; estimated max model length is914,688. This fails
  even 1x, and cannot meet the ≥1.6x capacity requirement.

The weight measurement shows one MoE layer added to a middle stage costs about
**2.35 GiB per GPU**. Any nontrivial contiguous re-partition must add a layer to
some stage: PP1-PP4 have only4.55-4.60 GiB available and cannot accept one; PP5
already has the largest per-token KV page from its draft layers (and only
accepts fewer target layers for that reason); moving layers to PP0 also fails
the same memory bound. Increasing gpu_memory_utilization cannot add2.35 GiB
without violating the per-GPU free≥1GiB rule (current minimum1539MiB).

## Decision

No layer-repartition change can satisfy the capacity (≥1.6x) and free-memory
constraints at the current TP4xPP6 + DSpark configuration. The step4 candidate
was rejected and the accepted step3 partition `15,12,12,12,12,9` was restored
as model216/test30 on the same six nodes. No code/config change retained from
step4. Revisit repartition only after FP8 KV (step7) or a different layout such
as TP2xPP12 (step5) creates headroom.
