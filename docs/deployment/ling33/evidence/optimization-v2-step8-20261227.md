# Optimization v2 step 8: final rollout

Date: 2026-12-27/28. The user selected TP2×PP12 + the mixed DSpark schedule.
Production route `ling-3.3-flash` (route117) was kept serving throughout the
node-switch rollout: an old-config rollback instance was started first on the
former experiment nodes, route117 was moved to it, and only then were the old
production nodes released for the final TP2 instance.

## Final configuration (model224)

- Model name: `ling-3.3-flash`; replicas 1, ready 1.
- Image/backend: `arm64-sm80-v035-20261227-1226-9654fa0c` /
  `v035-ling33-20261227-1226-custom`.
- Parallelism: TP2 × PP12, partition
  `9,6,6,6,6,6,6,6,6,6,6,3`.
- DSpark: formal adapter directory `/root/Models/Ling-3.3-flash-dspark-adapter`
  (config SHA256 `0ad383aaeff3980513cf5716da35e6a1ca96ad61baf8a744d0b9b70bc6625c42`,
  same as the validated test adapter; capture layers `[56,64,72]` in outer
  config / `[55,63,71]` in `dspark_config` raw ids), mixed schedule
  `[[1,1,5],[2,4,3],[5,8,2]]`.
- Mooncake: `kv_both`, `save_decode_cache=true`, async/prefetch on,
  `cache_prefix=ling33-dspark-tp2pp12b-20261227` (the prefix in which the
  step-5 TP2 instance stored the known-needle prompt).
- `gpu_memory_utilization=0.88`, block1152,
  `prefix_cache_retention_interval=34560`, max_model_len 1048576,
  max_num_seqs 8, max_num_batched_tokens 8192, startup warmup 131071 tokens.
- Final nodes: `newapi-A100-0013` (head), `newapi-A100-0027`,
  `newapi-A100-0019`, `newapi-A100-0044`, `newapi-A100-0004`,
  `newapi-A100-0051`. This is a different six-node pool from the step-5/6
  experiment nodes (`0007/0038/0016/0018/0017/0021`).

## Node switch and rollback

1. Backed up the pre-change models 211/222, route117, target128 and worker
   labels to `m:/root/ling33_step8_pre_backup_20261227.json`.
2. Collected the TP2-era Triton cache union from the six experiment nodes:
   2,069 files / 168 MiB, tar 129 MiB at
   `/root/Models/_gpustack/triton_tp2_step8_20261227.tar`.
3. Seeded the union into the persistent GPUStack cache volumes of the six
   final nodes. Verified the final containers reused those volumes; startup
   wrote only 0–136 extra files per node rather than a full fresh cache.
4. Stopped experiment model222 and started old-config rollback model223
   (`ling-3.3-flash-rollback`, old image `...20261226-2212-6ec8c8a2`,
   old TP4×PP6 config, old Mooncake prefix) on the six experiment nodes.
5. After rollback223 was ready, route target128 was switched to model223.
   The gateway request to `ling-3.3-flash` returned `ROLLBACK_OK`, proving
   the public route remained available.
6. Stopped old production model211, cleaned its nodes, and created final
   model224 on the new six-node pool. Route117 stayed on rollback223 while the
   final instance loaded. `gpucheck-1-0004` was replaced in the final pool by
   accessible `newapi-A100-0051` because the former is not SSH-reachable for
   cache seeding.
7. Rollback payload and final payload are archived as
   `step8_20261227/model_rollback_payload.json` and
   `model_final_payload_frozen.json`. Rollback target/state was saved before
   the final route cutover.

The final instance started at 23:46:34 (startup warmup finished in 9.0 s
after model loading). JIT-monitor warnings appear when Triton loads cached
kernels, so they are not by themselves cache misses; the cache-file delta is
the direct evidence.

## Final-instance capacity and memory

- At gpu0.88, `GPU KV cache size: 2,688,608 tokens`, maximum concurrency
  **2.56x 1M** (well above the 1.6x requirement and enough for two full 1M
  requests).
- Available KV per stage from driver logs: PP0 8.88 GiB; PP2/PP4/PP6 ~7.2–7.9
  GiB; PP8 ~7.22; PP10 ~7.74 GiB.
- During two concurrent ~932k-token requests, minimum physical
  `nvidia-smi memory.free` across all 24 GPUs was **2,557 MiB** on
  `newapi-A100-0004` GPUs 2/3. All cards stayed above the 1 GiB acceptance
  line. At 0.92 the same workload previously hit 5–61 MiB, so 0.88 is retained.

## Cold 1M, cross-node Mooncake hit and concurrency

- Fresh cold 1M prompt on final224 (salt `optv2-s8cold944k`): **967,092
  tokens, TTF 53.247 s, 18,162 tok/s**, `cached_tokens=0`, local and external
  cache-hit deltas 0. Compared with the TP4 step-3 baseline 66.83/67.63 s this
  is 20.3% faster cold TTF.
- Cross-node external hit: re-sent the step-5 needle prompt
  `optv2-s3-fix-needle` (963,104 tokens, needle 728465) on final224. Before
  the request external hits were 0 (only 131,071 startup-warmup queries);
  after it external hits were **963,072** and the answer was **728465**
  (`contains_needle=true`), TTF **5.14 s**, total 6.33 s. The prompt had been
  stored by model218 on a different six-node pool under the same prefix.
- Two concurrent cold requests (target 1M): 931,820 and 932,519 tokens, both
  running (`running=2`, `waiting=0`), TTF **100.69 / 99.19 s**, both finished
  normally; no OOM.
- Long/short mix: long needle prompt 937,228 tokens had TTF **54.58 s** with
  needle **742613** correct; a short request inserted 45 s later returned
  `OK` in **8.74 s**.

## Functional regression (all passed)

- thinking off: `1+1` → `2`, no reasoning.
- thinking on: reasoning and content both emitted (reached max_tokens 1024,
  reasoning_tokens 819).
- JSON mode (`response_format=json_object`): valid object
  `{"answer": 4, "reason": ...}`.
- Stop words `["END_XYZ","STOP_ABC"]`: stopped at the first stop sequence,
  content `alpha`, finish_reason `stop`, no stop string or trailing text.
- Image: correctly described the red background/white square/blue circle test
  image.

Raw outputs: `step8_20261227/step8_final_regression.json` and
`step8_final_regression.txt`.

## Quality

- GSM8K 100 questions ×3 on final224: **97 / 96 / 97** (thinking off,
  max_tokens 1024, concurrency 8). Scores match the earlier ~98/100 baseline
  within temperature-0 nondeterminism.
- IFEval 541 questions ×3 (thinking off, max_tokens 2048, concurrency 8):
  **prompt-level 85.77% / 87.06% / 88.54%** (mean 87.12%) and
  **instruction-level 90.17% / 91.01% / 91.85%** (mean 91.01%), all three
  runs with 0 errors. Raw JSONL, scored JSONL and summary files are under
  `step8_20261227/`; `quality_summary.json` contains the exact aggregate.

## Final route and replica state

After all quality runs passed, route target128 (`route117`, public name
`ling-3.3-flash`) was cut from rollback model223 to final model224. The target
state became **active**, route117 reports **targets=1, ready_targets=1**, and
the gateway returned `FINAL_TP2_OK` (and `ROUTE_FINAL_OK` after updating the
route description to the final TP2×PP12 config).

Per a follow-up user request, rollback model223 was then deleted and its six
nodes cleaned. The final model224 configuration was kept unchanged and scaled
to **2 replicas** on the combined 12-node pool. Final state:
`ling-3.3-flash replicas=2, ready_replicas=2`:

- replica 1 head `newapi-A100-0013` (`10.0.0.69:40010`), nodes
  `0013/0027/0019/0044/0004/0051`;
- replica 2 head `newapi-A100-0018` (`10.0.0.99:40033`), nodes
  `0018/0007/0016/0017/0038/0021`.

Both instances answer direct requests, and 12 gateway requests added 8 stop
successes to replica 1 and 4 to replica 2, confirming load-balanced serving.
Only `ling-3.3-flash` remains among Ling 3.3 model definitions; the old
TP4×PP6 payload is archived as `model_rollback_payload.json` for manual
rebuild if ever needed.
