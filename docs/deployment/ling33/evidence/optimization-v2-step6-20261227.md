# Optimization v2 step 6: DSpark draft-count sweep on TP2×PP12

Date: 2026-12-27. This sweep followed the user's re-prioritization: cold 1M TTF
is first priority, while output speed remains important. TP2×PP12 won cold
prefill but had slower low-concurrency decode, so step 6 tested whether DSpark
draft-count tuning could recover streaming throughput.

No code change was made. The only variable was
`num_speculative_tokens_per_batch_size` in the speculative config; image,
TP2×PP12 partition `9,6,6,6,6,6,6,6,6,6,6,3`, Mooncake, gpu0.92 and all other
settings stayed fixed. DSpark's capture layers `[56,64,72]` and target model
were unchanged.

## Configurations

- Previous schedule (used in step 5): `[[1,4,5],[5,8,2]]` — K=5 for batch
  1–4, K=2 for batch 5–8.
- K=3 scan: `[[1,8,3]]`.
- K=2 scan: `[[1,8,2]]`.
- Selected mixed schedule: `[[1,1,5],[2,4,3],[5,8,2]]` — K=5 at batch 1,
  K=3 at batch 2–4, K=2 at batch 5–8.

The 82-token prompt, `max_tokens=1500`, temperature 0 and streaming benchmark
are unchanged from step 5. `aggregate` is completion tokens divided by wall
time; run-to-run acceptance and completion lengths vary, so c8 is reported
as a distribution.

## c1/c4/c8 short-request throughput

| schedule | c1 aggregate tok/s | c4 aggregate tok/s | c8 aggregate tok/s |
|---|---:|---:|---:|
| previous K5/K2 | 38.41 | 112.30 | 185.72 |
| all K=3 | 36.97 | 116.41 | 173.19 |
| all K=2 | 36.60, 35.68 | 110.79, 105.26 | 175.19, 204.68, 190.09, 198.94, 194.68 |
| selected mixed, 3 runs | 37.06, 38.94, 38.13 | 117.96, 118.30, 115.46 | 199.14, 196.83, 180.54 |

TP2×PP12 mixed-schedule averages: c1 38.04 tok/s, c4 117.24 tok/s, c8 median
196.83 tok/s. Relative to the previous TP2 schedule, c4 improves by 4.4% and
c8 median improves from 185.7 to 196.8 tok/s; c1 is unchanged at about 38
tok/s. Relative to the TP4×PP6 baseline (c1 51.15, c4 164.05, c8 188.46),
the TP2 candidate is still 25.6% slower at c1 and 28.5% slower at c4, while c8
is at parity or better. The remaining c1/c4 gap is the fixed latency of
traversing 12 PP stages per decode step; draft-count tuning cannot remove it.

Accepted length on the mixed candidate: c1 1.861–1.951 tokens/draft step, c4
1.892–1.954, c8 1.819–1.828. DSpark acceptance is healthy; it is not the cause
of the low-concurrency slowdown.

## Long-context and concurrency validation

- Final mixed schedule, two fresh 1M prompts: **54.17 s** (967,841 tokens) and
  **54.09 s** (968,073 tokens), i.e. about 17.9k tokens/s. This matches the
  step-5 TP2 range of 55.12/54.38 s; changing draft count did not affect
  prefill.
- Two concurrent cold ~893k-token requests: prompt tokens 893,512 and 893,677,
  both running simultaneously (`vllm:num_requests_running=2`,
  `num_requests_waiting=0`), both returned 16 tokens successfully. TTF was
  95.22 s and 95.43 s. Capacity remained 3,149,459 KV tokens (3.00x 1M).
- During that concurrent test, minimum physical free GPU memory was 61 MiB on
  one stage; no OOM occurred. The low physical free reading is PyTorch
  allocator cache, but production headroom still merits a gpu-memory-utilization
  margin check before the final switch.
- Final mixed schedule GSM8K first 20: **19/20**, matching the baseline.

The planned `vllm bench forward` 24/48-token microbenchmark was not required
for the decision: this serving A/B measures the same end-to-end DSpark +
pipeline latency and acceptance, and directly identifies the per-batch K
schedule. Evidence is under `step6_20261227/`: all K-scan JSONs, three mixed
replicates, two long-context runs, concurrent-request JSONs and scored GSM8K.
