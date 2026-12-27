# Optimization v2 step 3: Ling CSA prefill rows sharded over TP

Date: 2026-12-27. Baseline image: `arm64-sm80-v035-20261227-1132-cdbe8f18`
(commit cdbe8f184f). Implementation commit **9654fa0c53**, image
`arm64-sm80-v035-20261227-1226-9654fa0c` (digest
`sha256:3675d104fc3564f0e2adaf1ca8533d3997aee322ae41f494b28850b1fa4d608d`),
backend version `v035-ling33-20261227-1226-custom`. All 72 nodes pulled and
digest-verified the image.

## What changed

Previously every TP rank in a PP stage gathered the full compressed key cache
and scored all prefill rows for `csa_prefill_indices_sm80`; the four TP ranks
computed identical top-k block selections. Now:

- `_row_shard(rows, tp_group)` assigns contiguous row ranges across the TP
  ranks. For rows divisible by TP (e.g.8192 on a full chunk) every rank gets an
  equal 1/4 share; for nondivisible rows the shares differ by at most one and
  `GroupCoordinator.all_gatherv(..., sizes=...)` handles them. Rows smaller
  than the TP size keep the unsharded full-row path.
- Each rank converts only its local query rows to BF16, runs the Triton score
  kernel and `top_k_per_row_prefill` for those rows, sorts the selected block
  ids, and all-gathers only the **top-k block ids** with the real TP group.
  Every rank then reconstructs the full `topk_indices_buffer` token indices
  (complete blocks expanded by ratio plus the partial tail) using the same
  `torch.where(complete<=topk,dense,expanded)` rule as before.
- `csa_prefill_indices` (SM90 fused path) and the Python fallback remain
  unchanged. The SM80 caller passes `tp_group=get_tp_group()`.

## Correctness (A100)

- Repo tests on A100: `tests/models/bailing_v3/test_csa_prefill_sm80.py`
  **10 passed** with the new implementation (including row_shard_bounds and
  row_sharded_matches_fallback cases).
- Real TP4/NCCL check in the built image (`eval/tp4_csa_shard_check.py`, run
  inside one six-node worker with all four GPUs) passed all 5 cases on all 4
  ranks: **20/20 ok**. Cases covered:
  - `(prefix=0, rows=5)`: dense short context, no all-gather early return
  - `(2047, 5)`: crosses the block boundary and has mixed dense/sparse rows
  - `(4000, 5)`: nondivisible rows, variable-size all-gatherv
  - `(5000, 8)`: divisible rows
  - `(5000, 3)`: fewer rows than TP, unsharded fallback
- Each rank's sharded output was compared **bit-for-bit** to the unsharded
  `csa_prefill_indices_sm80(..., tp_group=None)` output and to the
  `csa_select_tokens` fallback; all comparisons were exact.
- A previous single-GPU fake-group test also checked each rank's local selected
  blocks against the unsharded selected-block reference for the same cases.

## Performance and regression (A100, same pinned six nodes)

Step3 experiment model214/test28 runs the new image on the same pinned six
nodes with `kv_both`, same DSpark/partition/gpu0.92/block1152 config and prefix
`ling33-dspark-csa-shard-20261227`. Startup capacity stayed **1,838,345 tokens
(1.75x)**.

Fresh prompts, target1120000, calibrated by the real Ling tokenizer to the same
length as step2:

| Prompt tokens | Step2 before (no shard) | Step3 after (TP row shard) | Speedup | Step3 tok/s |
|---:|---:|---:|---:|---:|
| 967,841 | 83.18 s | **66.83 s** | 19.6% | 14,482 |
| 968,073 | 82.15 s | **67.63 s** | 17.7% | 14,314 |

This meets the plan target of **≥14,000 tok/s** for ~97万 tokens (both fresh
runs). No cold/warm-up prefix hit was used; new prefix and fresh salts.

- Near-1M needle after sharding: prompt963,104, depth0.5, needle `728465`;
  answer exactly `728465`, TTF **66.32 s**, 7 completion tokens.
- Per-stage free GPU memory during the long request: PP0 3469 MiB, PP1 1541
  MiB, PP2 1543 MiB, PP3 1539 MiB, PP4 1543 MiB, PP5 2087 MiB; minimum1539
  MiB >1 GiB, running1/waiting0.
- GSM8K first20 on model214: **19/20**, 0 errors, same as previous baseline.
  (`step3_csa_shard_gsm8k_20_scored.jsonl`.)

Raw files: `step3_optv2-s2-queuefix-pass1.json`,
`step3_optv2-s2-queuefix-pass2.json`, `needle_963k.txt`,
`step3_csa_shard_gsm8k_20.jsonl`, `step3_csa_shard_gsm8k_20_scored.jsonl`,
`tp4_real_group_results.txt`.

Step3 retains the row-sharding change. Production model211/route117 remains
the previous old-image rollback instance on the six production nodes; the
experiment stays on the fixed six pinned nodes.
