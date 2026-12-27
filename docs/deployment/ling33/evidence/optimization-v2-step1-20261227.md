# Optimization v2 step 1: Ling3 forced-tool grammar + remaining KDA sync

Date: 2026-12-27. Code commit **02d77bc469**. Image
`arm64-sm80-v035-20261227-0826-02d77bc4` (digest
`sha256:da8dad9a42f63ce6ce0278e759f1dbfcfdf47b56d6f6c48cf2efd8c8473691c9`),
pulled and digest-verified on all 72 nodes. Backend version
`v035-ling33-20261227-0826-custom`.

Experiment model **203** (`ling33-dspark-test18`) runs on six idle nodes with
the same validated DSpark config: DSpark layers [56,64,72], window KV,
block1152, maxlen1M, `VLLM_PP_LAYER_PARTITION=15,12,12,12,12,9`,
gpu-memory-utilization0.92, dynamic drafts `[[1,4,5],[5,8,2]]`, Mooncake
`kv_both` with prefix `ling33-dspark-cap-20261227f`. Startup capacity is
unchanged: **1,838,345 tokens (1.75x)**, no startup tracebacks. Gray route116
was deleted; production model176 and route115 were not touched.

## Forced tool calls: all six combinations pass 40/40

Harness: `eval/ling3_tool_acceptance.py`. Tools omit `"strict": true`, so the
request exercises the new Ling3 grammar. Modes: `required`, named function and
parallel (two distinct tool calls); each with `enable_thinking` off/on. Each
combination is 40 deterministic city/unit/time cases and validates tool name,
JSON arguments and exact values.

| Mode | Thinking | Passed |
|---|---|---:|
| required | off | 40/40 |
| required | on | 40/40 |
| named function | off | 40/40 |
| named function | on | 40/40 |
| parallel | off | 40/40 |
| parallel | on | 40/40 |

Same harness on the pre-fix image (required/off) was 35/40: malformed arg XML
or empty args, plus one length termination. Raw outputs are in the JSON files in
this directory (`required_off.json`, `named_on.json`, ...). This is our harness,
not the user's earlier 25/40 prompt set; the direct claim here is 40/40 in every
combination on the new image and a reproducible pre-fix failure on the same
harness. `old_required_off.json` is the pre-fix control.

## KDA A100 output equivalence

Fixed seed42, B=1, H=16, D=128, BF16 with cu_seqlens `[0,T]`, T=30/512/1000.
Old image and new image were run in their actual model containers on A100.
SHA-256 over contiguous output tensor bytes (`o` and final state `ht`) is
**byte-for-byte identical at all three lengths**. See `kda_old_hashes.txt` and
`kda_new_hashes.txt` (script `eval/kda_compare.py`).

## 1M prefill TTF (Mooncake enabled, fresh prompts)

The old model202 was measured immediately before replacement with a fresh
`target-tokens=1104750`, salt `optv2-step1-1m-a` request. After replacement, two
new fresh prompts with the same target length and different salts avoid any
self/Mooncake hit. TTF is first generated content/reasoning token, temp0,
thinking off, max_tokens800.

| Image | Salt | Prompt tokens | TTF s | tok/s | Total s |
|---|---|---:|---:|---:|---:|
| old (before) | optv2-step1-1m-a | 1,039,492 | 114.98 | 9,040 | 128.97 |
| new (step1) | optv2-step1-1m-b | 1,039,598 | 114.80 | 9,056 | 124.24 |
| new (step1) | optv2-step1-1m-c | 1,040,138 | 115.30 | 9,022 | 125.40 |

**Result: no measurable TTF improvement from the remaining KDA sync fix**
(old114.98s vs new114.80/115.30s, within about0.3% noise). The KDA change is
output-equivalent and removes a host sync, but on this 1M prefill path it did
not reduce wall time; do not count it as a speedup. The grammar fix is the
functional reason step1 is retained. Raw results are `old_1039k_ttf.json`,
`step1_new_1m_b.json`, `step1_new_1m_c.json`.

## Step regression checks

- **1M needle**: fresh prompt, 998,404 tokens, depth0.5, needle`593847`;
  answer exactly `593847`, TTF109.91s, 7 completion tokens, no error.
  A shorter 804,009-token needle also answered correctly (`846219`, TTF83.76s).
- **Per-stage free memory** during/after the long requests (MiB per GPU):
  PP0 3471, PP1 1541, PP2 1671, PP3 1541, PP4 1545, PP5 2087; all four GPUs
  per stage identical, minimum1541MiB >1GiB. `running=1, waiting=0` during
  needle and both zero after.
- **GSM8K first 20**: 19/20 correct, 0 errors, max_tokens768, temp0, thinking
  off, concurrency4. The earlier layer-fixed test13 first20 was also19/20 and
  the only miss was the same item `gsm8k-119`; no regression on this check.
  Raw run/scored JSON are in this directory.

## Decision / next

Step1 is functionally accepted: tool-call failure is fixed, KDA output is
unchanged, and 1M TTF is flat. Because step1 did not close the Mooncake gap, go
to step2: measure the current Mooncake overhead, then isolate with
`kv_role=kv_consumer` + `save_decode_cache=false` (read-only) before changing
any code; restore `kv_both` after the isolation run.
