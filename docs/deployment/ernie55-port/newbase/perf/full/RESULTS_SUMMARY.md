# ERNIE-5.5 full-model TP4xPP5 benchmark summary

> **Lead review (2026-12-11), read before quoting any number below:**
> 1. The S1 `131072` row (44.44 s) includes first-request Triton JIT compilation. The JIT cache
>    (`/root/ernie_full/jitcache` -> `/root/.cache`) persisted into S2-S5, so S4's 15.48 s is warm.
>    The two rows are not comparable; do not quote "2.87x at 116K". The warm PP5 reference is
>    `P3-pp5-1m-vs-dsv41.md` (128K: 19.2 s), i.e. roughly 10-20% gain at that length.
> 2. The 1M rows are comparable (both after the 131072 request in the same server). The "1M" target
>    is 928,781 actual prompt tokens. S1 244.19 s -> S4 136.49 / 135.38 s = 1.79x.
> 3. The S4 logprob difference on the short prompts comes from `ERNIE_VHA_AR_DTYPE=bf16` alone:
>    ShardQ never splits a step whose longest sequence is <= `index_topk` (2048).
> 4. `cmp_lp.py`'s KL(top-5) fills tokens missing from one side's top-5 with logprob -30, which
>    inflates KL whenever the top-5 sets differ. Quote top-1 agreement (55/60) and mean|dlogprob|
>    (0.034) instead of KL 0.24.
> 5. S4/S5 ran at chunk 2048 (8192 and 4096 did not fit 1M), so they are VHA-bf16 + ShardQ only,
>    not the slice's V5.


Nodes: llm41 head/rank0 (10.0.0.195), llm45 rank1, llm44 rank2, llm50 rank3, llm58 rank4. All were GPUStack maintenance-reserved. Production NCCL env only. Container and measurement artifacts are in `artifacts/`.

## Important configuration deviations

- S2/S3 DSpark could not admit a 1M-token request at `gpu_memory_utilization=0.85` because the bundled draft adds approximately 7.45 GiB of model weights on the last pipeline stage. They were therefore run with `--max-model-len 262144`, which is sufficient for all required decode/greedy measurements. No DSpark long-context TTFT was required.
- S4/S5 at `--max-num-batched-tokens 8192` and `4096` could not admit 1M at util 0.85. The final successful fallback was `--max-num-batched-tokens 2048`, the same chunk size as baseline. Thus S4/S5 measure VHA bf16 all-reduce + indexer ShardQ, but not the larger-chunk component of the original V5 definition.

## Server startup table

| server | config | KV cache | status |
|---|---|---:|---|
| S1 | baseline, max len 1,048,576 | 1,479,259 tokens; 1.41x at 1M | ready |
| S2 | DSpark k=3, max len 262,144 | 488,344 tokens; 1.86x at 262K | ready |
| S3 | DSpark default k=7, max len 262,144 | 448,109 tokens; 1.71x at 262K | ready |
| S4 | VHA bf16 + ShardQ, chunk 2048 | 1,481,282 tokens; 1.41x at 1M | ready |
| S5 | S4 + PP partition 10,9,9,8,7 | 1,948,685 tokens; 1.86x at 1M | ready |

Every ready server had 24 `dsa layer ok` lines and 20 strict-load `uncovered=0 truncated=0` lines across the five ranks. S3 log confirms `num_spec_tokens=7`. S5 partition was verified by DSA-line distribution: rank3 has two DSA layers and rank4 one.

## Decode and speculative decoding

| server | c | TPOT mean | TPOT p50 | mean tok/s/request | aggregate tok/s | mean acceptance length |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 1 | 29.25 ms | 29.16 ms | 34.27 | 80.20 | — |
| S2 k=3 | 1 | 12.78 ms | 12.57 ms | 79.58 | 251.60 | 2.6256 |
| S3 k=7 | 1 | 13.30 ms | 11.80 ms | 78.85 | 203.78 | 3.0281 |
| S1 | 8 | 114.58 ms | 114.77 ms | 8.74 | 68.79 | — |
| S2 k=3 | 8 | 50.62 ms | 48.94 ms | 19.95 | 136.11 | 2.6435 |
| S3 k=7 | 8 | 55.95 ms | 53.90 ms | 18.10 | 118.62 | 2.9588 |

S2 per-position acceptance: c1 .801/.513/.312; c8 .808/.518/.318.
S3 per-position acceptance: c1 .790/.487/.309/.192/.127/.078/.044; c8 .776/.482/.303/.178/.114/.065/.042.

## Greedy common-prefix lengths (characters)

S1a vs S1b were identical for the full outputs: code 1165/1165, essay 452/452, json 650/650, math 653/653.

| comparison | code | essay | json | math |
|---|---:|---:|---:|---:|
| S2 vs either S1 capture | 120 | 50 | 178 | 549 |
| S3 vs either S1 capture | 517 | 50 | 239 | 549 |

Lengths are in `S2/analysis.txt` and `S3/analysis.txt`.

## Logprob comparison

Noise floor S1a vs S1b: top-1 60/60 = 100%, mean|dlogprob| 0, KL 0, identical PPL 3.961115322313204.

S1a vs S4 and S1b vs S4 were identical:

- top-1: 55/60 = 91.7% (below the 95% gate)
- mean|dlogprob|(top1): 0.0340, max 0.1657
- mean KL(top-5): 0.2398 (above the 0.02 gate)
- PPL: 3.9690397946339693 vs 3.961115322313204, +0.20%

## Cold TTFT

| server | prompt tokens | TTFT | prefill tok/s | needle |
|---|---:|---:|---:|---|
| S1 | 116,115 | 44.44 s | 2,613 | ok |
| S1 | 928,781 | 244.19 s | 3,804 | ok |
| S4 2048 | 116,116 | 15.48 s | 7,502 | ok |
| S4 2048 | 221,456 | 27.65 s | 8,009 | ok |
| S4 2048 | 928,781 | 136.49 s | 6,805 | ok |
| S4 2048 repeat | 928,781 | 135.38 s | 6,860 | ok |
| S5 2048 repartition | 928,780 | 148.81 s | 6,241 | ok |

At 1M, S4 is about 1.79x faster than baseline; S5 is about 1.64x faster than baseline but slower than S4 despite its larger KV cache.

## Blockers and tracebacks

1. S2 first failure: `ValueError: Ernie5_5ForCausalLM does not support dspark with pipeline parallelism` from `eagle3_utils.verify_supports_aux_hidden_states_over_pp`.
2. S2 second failure: `AttributeError: 'SpeculativeConfig' object has no attribute 'use_eagle'` at plugin `model.py:334`.
3. S2 1M capacity failure: need 3.52 GiB, effective available 1.71 GiB, estimated max len 380,160.
4. S4 8192 capacity failure: need 5.53 GiB, available 2.58 GiB, estimated max len 45,248.
5. S4 4096 capacity failure: need 4.19 GiB, available 4.15 GiB, estimated max len 1,031,936.

Full logs are in the corresponding blocker directories. No traceback occurred after the final S2/S3/S4/S5 servers became ready.

## rc5_native changes

`docs/deployment/ernie55-port/newbase/ernie_compat/rc5_native.py` remains uncommitted. Final diff: 271 insertions, 3 deletions. In addition to the previously approved patches, this campaign added:

- `_patch_dspark_pp_local_aux`: permits DSpark+PP only when every aux capture layer is local to the final PP stage (true for capture ids 41/42/43 in the default [8,9,9,9,8] split); otherwise the original guard still runs.
- `_patch_spec_config_legacy_api`: restores `use_eagle()`/`uses_draft_model()` compatibility using the modern target-hidden-state semantics.

## Cleanup

`ernie_full` containers were removed from llm41, llm45, llm44, llm50 and llm58. Final state on each: four GPUs, each at 4 MiB, no `ernie_full`, no `*-run-0`. GPUStack maintenance flags were not touched.
