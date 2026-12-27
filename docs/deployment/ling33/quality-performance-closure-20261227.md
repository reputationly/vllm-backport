# Ling 3.3 A100 quality/performance validation — current conclusion (2026-12-27)

This is the consolidated, reviewable state of the plan in
`quality-performance-plan-20261227.md`.  Production was never stopped for the
experiments below; model176 is on image `490222b52b18`, backend
`v035-ling33-20261226-2212-custom`, **1 replica ready**.

## 1. Done: save_decode_cache=false A/B (Mooncake retained)

Only `save_decode_cache` was switched to false on one instance; Mooncake stayed
enabled. Prompt 931,218 -> TTF 101.13s, needle at 315,271 correct; equal-length
baseline ~101.2s. No gain; PP5 free memory stayed ~2449 MiB. Reverted to true.
See `evidence/ling33_r3_savefalse_single1m.json` and plan §R1/R2.

## 2. Done: startup warmup and cache distribution

- Warmup with 131,072 tokens used a chunk length that is a multiple of 16, so it
  did not cover the final non-multiple chunk of a real 1M prompt.  The
  `kda_gate_fwd_kernel` compiled on the first real request.
- With `VLLM_STARTUP_WARMUP_TOKENS=131071` (15*8192+8191) and the code change
  `SamplingParams(max_tokens=2, ignore_eos=True, skip_reading_prefix_cache=True)`,
  warmup 12.9s and a fresh 935,615-token request: **no new JIT**, TTF 103.25s,
  needle 407,125 correct.
- Triton cache seeded to all 12 candidate nodes (local persistent volumes, not
  NFS runtime sharing); union 4163 files / 197 MiB, seed at
  `/root/Models/_gpustack/triton_seed_ling33_20261227_r3.tar`.
  Evidence: `evidence/ling33_r3_warmuptail_single1m.json`.

## 3. Done: same-question quality evaluation (official API key was used and removed)

Conditions both sides: same fixed data, temp=0, top-level `enable_thinking=false`,
0 reasoning tokens, identical per-question prompt_tokens.

| Set | self-hosted | official |
|---|---:|---:|
| GSM8K 100 | 98/100 | 97/100 |
| IFEval 50 prompt-level | 78% (39/50) | 86% (43/50) |
| IFEval 50 instruction-level | 84.72% | 90.28% |
| Tool calls 10 | 10/10 | 10/10 |

GSM8K both miss 119 and 1042; official's 1024-token run also misses 623 and its
768 run instead misses 1105 (temp0 run-to-run variation).  One sample only —
not a stable capability ranking.  Full raw/scored results and
`comparison_20261227.md` are under `eval/results/`.
Official evaluation was ~6–8x faster per request in these tests.

## 4. Continued investigation: temperature=0 first-token logits drift

- Confirmed on short prompts: same input, temp0, unique cache salts, logprobs
  for the first token still differ; seed does not help.  Microbenchmarks of
  NCCL allreduce, BF16/FP16/FP32 matmul, Marlin FP8 linear, KDA, sparse MLA
  attention and common MoE shapes were bitwise deterministic.  Root cause is
  **not located**.
- `VLLM_BATCH_INVARIANT=1` cannot be used with this deployment: the current FP8
  block-quantized MoE explicitly rejects MARLIN (kernel not batch invariant).
  Switching to TRITON linear/MoE fails because Triton FP8 MoE does not support
  the current block quantization scheme.  A separate "prefix caching off" test
  did not reach ready (distributed-init failure), so it provides no evidence.
  Evidence: `evidence/determinism_batch_invariant_attempt_20261227.txt`.
- Residual risk: identical requests can return different first-token
  probabilities/answers at temperature 0.  Not suitable for strict
  reproducibility until an upstream batch-invariant FP8 MoE kernel exists.

## 5. DSpark feasibility: tested, **not currently deployable on A100 PP6**

Weights downloaded.  Built image `arm64-sm80-v035-20261227-0050-a208cc43`
(commit a208cc4361) with the missing Ling PP aux-hidden-state flag.  A flat
adapter config makes vLLM choose `LingV3ForCausalLMDSparkMLA` /
`LingDSparkSpeculatorConfig`; PP aux relay (layers 55/63/71) passes startup.
The test then fails on PP5:

```text
RuntimeError: LingV3ForCausalLMDSparkMLA needs the target input embedding,
but it is unavailable on this PP stage
```

The target input embedding lives only on PP0 and there is no cross-PP embedding
share/load path.  No acceptance-length or throughput numbers were obtained; no
DSpark production traffic.  Test image was not applied to model176.  Evidence:
`evidence/dspark_attempt_result_20261227.txt` and `dspark_vllm_config_adapter_20261227.json`.

## 6. Second replica: decision = do not add now

Evidence at decision time (2026-12-27):

- Single replica has `max_num_seqs=8`; metrics during all our eval traffic
  showed `num_requests_running=0`, `num_requests_waiting=0` at idle and log
  samples never showed waiting >0 (max running 4).  219 requests completed since
  this instance started, almost all from our evaluations — no production queue
  pressure evidence.
- A second replica would consume the six free nodes; it improves aggregate
  throughput/availability **but not single-request 1M TTF**, does not fix the
  quality gap (IFEval) or determinism, and DSpark is not viable.
- Keep one production replica and the six free nodes as capacity reserve.  Add
  a wrapper/alert and revisit when `Waiting>0` is sustained, queue latency grows,
  or an explicit availability requirement needs failover.  This decision is
  reversible.

## 7. Current state / evidence

- Production: model176 `ling-3.3-flash`, `ready_replicas=1`, no Mooncake config
  changes in this plan; health checked after every experiment.
- Plan details: `quality-performance-plan-20261227.md`.
- Eval sets, runners and raw/scored official + self results:
  `eval/README.md`, `eval/results/comparison_20261227.md`.
- Key commits: `1621e56938` (plan + savefalse A/B), `a208cc4361` (PP aux-relay
  flag), `ae8cc341d6` (DSpark evidence), `cdca8a5e4f` (determinism evidence),
  `3580c83dc9` (this closure).
