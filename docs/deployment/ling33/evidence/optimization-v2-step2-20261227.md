# Optimization v2 step 2: Mooncake connector overhead is PP0 queue starvation

Date: 2026-12-27. Image before fix: `arm64-sm80-v035-20261227-0826-02d77bc4`
(commit 02d77bc469). Fix commit **cdbe8f184f**, image build run
52102048395.

## Summary

The ~25 s Mooncake penalty is not in Mooncake read/write or KV transfer
code. With a KV connector, every in-flight batch can produce two outputs from
each rank (model output plus connector output). PP0's response queue is a
shared-memory single-reader queue with only six slots, enough for three
batches, while PP6 can have seven in flight. The PP0 `WorkerAsyncOutputCopy`
thread spins in `MessageQueue.acquire_write` with `sched_yield`, holding the
GIL and starving the PP0 main thread. This matches the observed 106 s vs
81.31 s prefill.

## Controlled TTF A/B (same six nodes, pinned)

The six nodes were pinned with a temporary worker label so the no-Mooncake
control and both connector configurations used the same machine set:
newapi-A100-0018, 0017, 0016, 0007, 0038, 0021. All runs use the same image,
PP partition 15,12,12,12,12,9, gpu0.92, block1152, DSpark [56,64,72], dynamic
draft schedule [[1,4,5],[5,8,2]], maxlen1M.

| Config | Prompt tokens | TTF s | vs no connector |
|---|---:|---:|---:|
| No connector (model207/test22, same salt/profile prompt) | 968,472 | **81.31** | baseline |
| Mooncake capacity-only, `kv_consumer`, lookup off, save off (model208/test23) | 968,472 | **105.37** | +24.06 s (+29.6%) |
| Mooncake `kv_both`, lookup/save on (model209/test24) | 968,472 | **106.15** | +24.84 s (+30.5%) |

Two other fresh prompts on the pinned no-connector control were 88.60/88.91 s
for 1,040,116/1,040,126 tokens. The earlier unpinned no-connector control was
88.58/88.57 s on the same-length targets, so placement was not the difference.

Because capacity-only (no lookup, no KV registration, no send/recv threads, no
writes) was equally slow, the earlier hypotheses (KV write path,
`save_decode_cache`, lookup metadata) were ruled out. `kv_both` and
`kv_consumer` both being slow also rules out consumer-only behavior. The only
common change is that configuring any KV connector makes all in-flight worker
ranks report connector output. The PP0 queue is only on the head node; the
other PP stages use network queues and are not limited by these six slots.

## PP0 GIL trace on A100 (strong confirmation)

On the pinned `kv_both` model209 (head `newapi-A100-0017`, PP0 worker pid259),
a fresh prompt of 957,979 tokens had TTF104.22 s. During its prefill, at t+30s:

```
py-spy dump --pid 259
py-spy record --gil --threads -d 20 -f raw -o pp0_kvboth_gil.folded --pid 259
```

The GIL-only 20 s trace has **1,146 samples**. **880 samples (76.8%)** are
thread 652 in:

```
WorkerProc.async_output_busy_loop
  -> WorkerProc.enqueue_output
  -> MessageQueue.enqueue
  -> MessageQueue.acquire_write (shm_broadcast.py:737-769)
  -> sched_yield / acquire_write.check
```

The PP0 main thread (259, `csa_prefill_indices_sm80` at that moment) has only
266 GIL samples (23.2%). The queue is 6 slots; each rank's two connector-aware
outputs per step and up to seven PP6 in-flight batches share the head-node
queue. The single mid-prefill dump is in `pp0_kvboth_mid1.dump`; it caught the
async thread between bursts in `Queue.get`, while the 20 s aggregate trace
captures the repeated `acquire_write` spin.

Raw files in this directory: `pp0_kvboth_gil.folded`,
`pp0_kvboth_mid1.dump`, `step2_kvboth_pp0trace.json`,
`pinned_nomoon_profile_p1.json`, `pinned_caponly_profile_p1.json`,
`pinned_kvboth_profile_p1.json`, and the earlier py-spy PP1/PP3/EngineCore
profiles. PP1/PP3 had no extra Mooncake Python frames; only PP0 was missing
from the earlier sampling.

## Fix

- `GroupCoordinator.create_single_reader_mq_broadcasters` gains
  `max_chunks=6` (default unchanged), passed through to
  `MessageQueue.create_from_process_group_single_reader`.
- The multi-node `WorkerProc._init_message_queues` call passes
  `max_chunks=2 * vllm_config.max_concurrent_batches + 2`. PP6 with async
  depth gives 16 slots. PP12 will scale automatically. Other callers keep the
  default six slots.
- Tests: `test_worker_response_queue_sizes_for_inflight_batches` checks the
  worker passes 16 for seven in-flight batches; a parameterized
  `test_enqueue_does_not_block_with_inflight_connector_outputs` checks 2×
  batches messages can be enqueued without a reader. Targeted run:
  **5 passed** (including adjacent `test_acquire_read_releases_slot_when_reader_raises`).

## Deployment note

The production model176 had been deleted during this diagnosis with the user's
earlier explicit authorization, then restored from the saved config backup on
the freed six nodes under model211 using the old image/backend version.
Route `ling-3.3-flash` (new id117) points to model211. The temporary pin labels
will be removed after validation.

## Fix validation on A100

Image **arm64-sm80-v035-20261227-1132-cdbe8f18** (digest
`sha256:9cd6eeeb8b1b2c4722d69614660f856fa43709491f3673d16b1a851c6c97860e`,
commit cdbe8f184f) was pulled and digest-verified on all 72 nodes; backend
version `v035-ling33-20261227-1132-custom`. The same pinned six nodes ran
model212/test26 with `kv_both`, same DSpark/partition/gpu0.92 config and a new
prefix `ling33-dspark-step2fix-20261227`. Startup capacity stayed
1,838,345 tokens (1.75x), no startup errors.

Two fresh prompts calibrated with the real Ling tokenizer (target1120000,
salts `optv2-s2-queuefix-pass1/2`) produced **967,841 / 968,073 tokens** and
TTF **83.18 / 82.15 s** (total97.41/94.55 s, completion758/663). Pre-fix on
the same nodes/prompt-size was **106.15 s at 968,472 tokens**; no-connector was
**81.31 s at 968,472 tokens**. Thus the fix removes ~23 s (22% faster than the
pre-fix 106 s run) and leaves only **2.3% / 1.0% above the no-connector
baseline**, below the 5% Mooncake target and below the required <85 s at
~97万 tokens.

- **Needle after fix**: prompt 962,748 tokens, depth0.5, needle`384927`; answer
  exactly `384927`, TTF82.68 s, 7 completion tokens.
- **Per-stage free GPU memory** during the long request: PP0 3469 MiB,
  PP1 min1539 MiB, PP2 1669 MiB, PP3 1541 MiB, PP4 1543 MiB, PP5 2087 MiB;
  all above 1 GiB, running=1/waiting=0.
- **GSM8K first20** on model212: **19/20**, 0 errors, temp0/thinking off,
  max_tokens768, concurrency4; same result as step1/old baseline. Scored via
  `score_quality_eval.py` (`step2fix_gsm8k_20_scored.jsonl`).
- **External hit after restart**: model213/test27 with the same prefix and
  config. Before the test `external_prefix_cache_hits_total=0`; resending the
  identical pass1 prompt produced **external_prefix_cache_hits_total=967,680**
  (queries increased by967,841) and TTF **7.92 s** for the 967,841-token
  prompt, completion800, no error. This confirms Mooncake load/hit remains
  functional after the queue fix.

Step2 acceptance is met. The production model176 config was restored on the
old image as model211 (route `ling-3.3-flash`, route id117, ready=1) as
rollback; production-node temporary labels were removed. The pinned experiment
label remains on the six experiment nodes for the next optimization steps.
