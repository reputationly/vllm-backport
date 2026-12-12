# ERNIE-5.5 on the reproducible rc5 base (2026-12-11)

Image: `crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-backport:arm64-sm80-ernie55-rc5base-20261211-d383c873`
(`sha256:8cd718ea1e56087738243cdc9e317ddecb5e2a2c0ddc15a66f9890451bf3a75f`), base `arm64-sm80-base-rc5-0ba926a0`.
TP4xPP5 on llm41 (head) / llm45 / llm59 / llm15 / llm17, GPUStack maintenance-reserved, production NCCL env, util 0.85, chunk 2048.
No bind-mounted code: everything ran from the image. Fresh JIT cache, so V1's first 131K request includes JIT.

| server | config | KV tokens (max len) |
|---|---|---|
| V1 | baseline | 1,479,535 (1M) |
| V2 | `ERNIE_INDEXER_SHARDQ=1` | 1M |
| V3 | V2 + `ERNIE_VHA_AR_DTYPE=bf16` | 1M |
| V4 | DSpark k=3 (`draft_sample_method=probabilistic`) | 262,144 |
| V5 | DSpark k=3 + ShardQ + `VLLM_PP_LAYER_PARTITION=10,9,9,9,6` | 1,662,077 (1M, 1.59x) |

All servers: 24 `dsa layer ok` lines, 20 strict-load `uncovered=0 truncated=0` lines, no tracebacks.

## New base vs old production base
V1 vs old S1 (old image): short-prompt logprobs bit-identical (60/60, max|d|=0, PPL 3.961115 both);
greedy outputs identical for all 4 prompts; 1M TTFT 245.41 s vs 244.19 s; decode c1 28.93 ms, c8 114.73 ms / 68.8 tok/s (old 29.25 / 114.58 / 68.79).

## TTFT (warm except V1 131K cold; needle found in every request)
| prompt tokens | V1 | V2 ShardQ | V3 ShardQ+VHA bf16 | V5 DSpark+ShardQ+partition |
|---|---|---|---|---|
| 116K | 17.48 s (cold 43.34) | 17.92 | 14.57 | 17.25 |
| 221K | 35.11 | 31.23 | 28.05 | — |
| 929K | 245.41 | 152.32 / 150.22 | 141.76 | 164.49 |

## Numerics
- ShardQ: long-text prompt logprobs (11,828 and 35,869 tokens, `long_lp.py`) bit-identical V2 = V4 = V5
  (V4 has no ShardQ). So ShardQ and the 10,9,9,9,6 partition do not change prefill output; DSpark does not change prefill.
- VHA bf16 (V3): short prompts top-1 55/60, mean|dlogprob| 0.034, PPL +0.20% (same as old S4);
  long text: ~10% tokens identical, mean|d| 0.016-0.019, max|d| 3.5, PPL +0.17% / +0.09%.

## GSM8K (first 200 test items, chat, thinking on, greedy, c=16, `gsm8k_chat.py`)
| run | correct | same text as V1a | wrong items |
|---|---|---|---|
| V1a | 196 | — | 12, 37, 119, 182 |
| V1b (noise floor) | 195 | 112 | 12, 37, 119, 182, 187 |
| V3 VHA bf16 | 196 | 101 (113 vs V1b) | 12, 37, 119, 182 |
| V4 DSpark | 196 | 108 (110 vs V1b) | 12, 37, 119, 182 |
| V5 DSpark+ShardQ+partition | 196 | 101 (104 vs V1b) | 12, 37, 119, 182 |
Item 119 hits max_tokens in V1b/V3/V4/V5. V1 is not batch-invariant at c=16, hence the run-to-run text differences.

## Decode
| server | c1 TPOT | c8 TPOT | c8 tok/s | accept len c1 / c8 / GSM |
|---|---|---|---|---|
| V1 | 28.93 ms | 114.73 ms | 68.8 | — |
| V4 | 12.87 ms | 53.81 ms | 127.9 | 2.63 / 2.60 / 3.17 |
| V5 | 12.31 ms | 45.59 ms | 147.7 | 2.66 / 2.56 / 3.17 |
GSM8K wall time: V1 581 s, V4 357 s, V5 318 s.
