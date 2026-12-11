Retry handoff state. Nodes exactly llm41 rank0/head 10.0.0.195, llm45 rank1 10.0.0.138, llm44 rank2 10.0.0.10, llm50 rank3 10.0.0.170, llm58 rank4 10.0.0.71. llm26 forbidden/production. No watchdog. Containers named ernie_full, scripts /root/ernie_full. Prior first attempt aborted because GLM production appeared on llm26; logs copied under perf/full/aborted_gpu_interference. Current scripts patched master/base .195. Measurement scripts already written: run_s1_measurements.sh, run_spec_measurements.sh, run_s4_measurements.sh, run_s5_measurements.sh. Launch helpers /tmp/launch_full.sh, stop/precheck. ENV delimiter semicolon.
Exact launches: S1 no env/extras. S2 spec json k3. S3 spec json omit num tokens. S4 env ERNIE_VHA_AR_DTYPE=bf16;ERNIE_INDEXER_SHARDQ=1 + --max-num-batched-tokens 8192. S5 same plus ;VLLM_PP_LAYER_PARTITION=10,9,9,8,7. Need manual checks, no maintenance flag changes.
03:35 UTC S1 launched on llm41 rank0/head, llm45 rank1, llm44 rank2, llm50 rank3, llm58 rank4. Precheck all clean. Measurement driver and transition daemons started (nohup, no watchdog). llm41/44/50/58 have partial JIT caches from prior llm26 attempt; llm45 fresh. Containers persist across variants.
03:35 first retry launch failed immediately because /tmp/launch_full.sh printf emitted an empty extra arg when no extras; vllm said unrecognized blank argument. Fixed: EXTRAQ empty unless $#>0. 03:37ish relaunched S1 successfully (no immediate CLI error), restarted measurement and transition daemons. Do not use stale launch helper without this fix.
Detailed continuation state at 03:36 UTC:
- S1 is now genuinely starting: API log passed arg parsing, no unrecognized arguments. Do not relaunch S1 unless it tracebacks/exits.
- run_s1_measurements.sh active on llm41. transition daemons active locally via nohup: /tmp/transition_s1_s2.sh and /tmp/transition_s2_s3_s4.sh. Logs /tmp/transition_s1_s2.log and /tmp/transition_s2_s3_s4.log.
- transition_s1_s2 waits for s1_measurements_done, stops all, prechecks, launches S2 k3 and starts run_spec_measurements.sh S2. transition_s2_s3_s4 chains S2->S3->S4. S5 is not automated; inspect S4 first and launch manually.
- There may be a waitdone filename/pattern bug in transition_s2_s3_s4: it lowercases filenames correctly but grep patterns are uppercase server names, matching actual output. Check if stuck.
- scp scripts copied to all nodes. Head-only measurement artifacts in /root/ernie_full/S1 etc. Rank logs are local per node as /root/ernie_full/SX_rankR.log and must be copied to head/local at end.
- Follow exact original handoff report requirements. cmp_lp comparisons still must be run after S1/S4 lp dumps: S1a vs S1b, S1a vs S4, S1b vs S4 using cmp_lp.py.
- Greedy prefix comparisons: prefix_cmp.py compares all rows jointly; may need pairwise compare S2 vs S1a and S2 vs S1b (same for S3). Write small script if needed.
- Decode summarize_decode.py computes approximate c8 wall as max total_s, not exact batch wall; acceptable but mention approximation unless exact timing files are added.
- Do not remove maintenance flags. Do not touch llm26. No watchdog.
KV
(EngineCore pid=698) INFO 12-11 03:56:25 [kv_cache_utils.py:1237] GPU KV cache size: 1,479,259 tokens, Maximum concurrency for 1,048,576 tokens per request: 1.41x
DECODE
{"file": "decode_c1.jsonl", "n": 4, "tpot_mean_ms": 29.25, "tpot_p50_ms": 29.16, "per_req_tok_s_mean": 34.27, "completion_tokens": 2048, "approx_batch_wall_s": 25.536, "aggregate_tok_s": 80.2, "ttft_mean_s": 5.166}
{"file": "decode_c8.jsonl", "n": 8, "tpot_mean_ms": 114.58, "tpot_p50_ms": 114.77, "per_req_tok_s_mean": 8.74, "completion_tokens": 4096, "approx_batch_wall_s": 59.543, "aggregate_tok_s": 68.79, "ttft_mean_s": 0.939}
TTFT
{"target": 131072, "prompt_tokens": 116115, "ttft_s": 44.44, "prefill_tok_per_s": 2613, "tpot_ms": 30.0, "needle_ok": true, "answer": "AR-151846"}
{"target": 1048576, "prompt_tokens": 928781, "ttft_s": 244.19, "prefill_tok_per_s": 3804, "tpot_ms": 31.9, "needle_ok": true, "answer": "AR-450624"}
LPCMP
L2 top-1 一致率: 60/60 = 100.0%   (门槛 >=95%)
mean|dlogprob|(top1): 0.0000  max 0.0000   (门槛 <=0.15)
mean KL(top-5): 0.0000   (门槛 <=0.02)
PPL  ref=[3.961115322313204, 227]  cand=[3.961115322313204, 227]
PPL 变化: +0.00%
GREEDY
{
  "code": {
    "common_prefix_chars_all": 1165,
    "lengths": [
      1165,
      1165
    ]
  },
  "essay": {
    "common_prefix_chars_all": 452,
    "lengths": [
      452,
      452
    ]
  },
  "json": {
    "common_prefix_chars_all": 650,
    "lengths": [
      650,
      650
CRITICAL automation bug discovered ~04:15 UTC: transition_s2_s3_s4 used bash4 lowercase expansion ${srv,,}, but macOS bash is 3.2, so waitdone malfunctioned and it blew through S2/S3/S4 launches without waiting. S2_wait=process-exited is therefore INVALID/not a DSpark failure: S2 was killed by the erroneous transition. S3 was never validly measured. S4 may currently be starting but order was violated. Need stop everything, fix/replace automation, rerun valid S2 then S3 then S4. S1 results are valid and preserved above. Do not trust any current S2/S3 logs/measurements.
04:20 UTC recovery: invalid S2/S3/S4 artifacts archived under /root/ernie_full/invalid_transition on nodes/head. The invalid S4 run is nevertheless genuine evidence that V5 with --max-num-batched-tokens 8192 cannot serve 1M on this hardware: ValueError available KV cache memory 2.58 GiB vs 5.53 GiB needed, estimated max len 45248. It had correct semicolon env and ShardQ active. Valid sequence restarted: S2 launched correctly with /tmp/launch_full.sh and spec k=3; fixed transition chain now handles S2->S3, then S4 first at 8192 and automatic archive/retry at 4096 if startup fails. Correct env delimiter is semicolon. Correct launcher is /tmp/launch_full.sh, not start_full.sh.
04:27 UTC valid S2 blocker #1: ValueError "Ernie5_5ForCausalLM does not support dspark with pipeline parallelism" from eagle3_utils.verify_supports_aux_hidden_states_over_pp. Analysis: bundled config dspark_target_layer_ids=[40,41,42], converted to capture ids [41,42,43]. Default PP5 partition [8,9,9,9,8] puts all capture layers on last stage [35,43), so no upstream PP aux relay is required. Implemented rc5_native _patch_dspark_pp_local_aux, a narrow validation bypass only when all aux capture layer ids are inside the final PP stage; otherwise original guard remains. Patch py_compile ok, sha256 60249144db680770caefc438225b3b126097c44610623493798558a97554b7da, distributed in-place to all nodes. Original blocker logs archived on nodes in /root/ernie_full/S2_blocker_pp_guard/. S2 relaunched.
04:31 UTC valid S2 blocker #2: rank4 workers crashed with AttributeError "'SpeculativeConfig' object has no attribute 'use_eagle'" at plugin model.py:334. Base 20261202 removed the legacy methods. Added _patch_spec_config_legacy_api: use_eagle() returns modern uses_target_hidden_states (true for dspark through DFlashSpeculatorConfig) and uses_draft_model() is method == draft_model. Archived logs in S2_blocker_legacy_api, redistributed rc5, relaunched S2.
04:36 UTC valid S2 blocker #3: draft loaded (96 params) and capture began, but startup failed KV capacity: need 3.52 GiB for one 1,048,576-token request, effective available 1.71 GiB, estimated max 380160. Cause is genuine memory footprint: rank4 model load 20.01 GiB vs 12.56 GiB on other stages because the 3-layer DSpark draft/MoE resides on last stage; at gpu_memory_utilization=0.85 only ~3.42 GiB total KV blocks fit there. No code traceback beyond this ValueError. Since S2/S3 require only short decode/greedy benches and no long-context requests, relaunching them with --max-model-len 262144 (duplicate argparse override appended after template value) while keeping util=0.85. This is an explicit necessary deviation; S1/S4/S5 retain 1M. Logs archived in S2_blocker_kv_capacity.
04:44 UTC S2 VALID RESULTS (max_model_len 262144 deviation): server ready. KV line: GPU KV cache size 488,344 tokens, max concurrency for 262,144 tokens/request 1.86x. Decode c1 n=4 tpot_mean=12.78ms p50=12.57 per-req tok/s mean=79.58 aggregate=251.6 ttft_mean=.476s (S1 29.25/34.27/80.2). Decode c8 n=8 tpot_mean=50.62ms p50=48.94 per-req=19.95 aggregate=136.11 ttft=1.162s (S1 114.58/8.74/68.79). Spec metrics c1: drafts 780, draft_tokens 2340, accepted 1268, mean acceptance length 2.6256, draft acceptance .5419, per-position .801/.513/.312. c8: drafts 1551, draft_tokens 4653, accepted 2549, mean acceptance length 2.6435, rate .5478, positions .808/.518/.318. Greedy prefix vs both S1a and S1b identical: code 120 chars (S2 len1061/S1 len1165), essay 50 (461/452), json 178 (639/650), math 549 (653/653). Artifacts /root/ernie_full/S2/analysis.txt. rc5 patches needed: last-stage-local PP aux guard + legacy spec config API shim. Transition to S3 succeeded with correct max len 262144.
Automation correction: discovered run_s4_measurements.sh emits lowercase s4_measurements_done/s4_wait while first fixed chain waited uppercase, so it would have hung. Killed old chain before S3 completion and started transition_s3_s4_fixed2 with correct markers. S5 script corrected likewise. S3 confirmed num_spec_tokens=7 in engine config.
04:50 UTC S3 VALID RESULTS (default k confirmed num_spec_tokens=7; max_model_len 262144 deviation): KV line 448,109 tokens, concurrency 1.71x at 262144. Decode c1 n=4 tpot_mean=13.30ms p50=11.80 per-req tok/s mean=78.85 aggregate=203.78 ttft=.487s. Decode c8 n=8 tpot_mean=55.95ms p50=53.90 per-req=18.10 aggregate=118.62 ttft=1.135s. Metrics c1: drafts 676, draft_tokens 4732, accepted 1371, mean acceptance len 3.0281, rate .2897, positions .790/.487/.309/.192/.127/.078/.044. c8: drafts 1385, draft_tokens 9695, accepted 2713, mean len 2.9588, rate .2798, positions .776/.482/.303/.178/.114/.065/.042. Greedy prefix vs S1a (and need verify b but likely same): code517 len1139/1165, essay50 len467/452, json239 len654/650, math549 len653/653. Transition S4 8192 launched ~04:50.
04:56 UTC S4 capacity results: exact 8192 attempt failed need 5.53 GiB vs effective available 2.58 GiB (earlier invalid-order but valid config) / in-order archived 8192 likely similar; prescribed 4096 attempt then failed by only 0.04 GiB: need 4.19 GiB vs available 4.15 GiB, estimated max len 1,031,936. max_num_seqs cannot help the max-len admission calculation and transient memory is prefill-dominated. To keep max_model_len exactly 1,048,576 and gpu util exactly .85, relaunching S4 at --max-num-batched-tokens 2048 (baseline chunk size). This means measured "S4" is VHA bf16 + ShardQ without the larger-chunk part of original V5; 8192/4096 negative capacity evidence is preserved. Logs archived in S4_4096_capacity and S4_8192.
05:00 UTC S4 at 2048 SERVES: KV 1,481,282 tokens, concurrency 1.41x at 1M. dump_lp done. cmp noise floor S1a/S1b: top1 60/60, dlogprob0, KL0, PPL identical. S1a vs S4 and S1b vs S4 identical results: top1 55/60=91.7% (below 95 gate), mean|dlogprob| .0340 max .1657, mean KL(top5) .2398 (above .02 gate), PPL 3.9690397946339693 vs 3.961115322313204 = +0.20%. TTFT so far: 116116 tokens TTFT15.48s 7502tok/s needle ok; 221456 tokens 27.65s 8009tok/s needle ok. Remember this is 2048 fallback, not original 8192/4096 V5 chunk.
05:04 UTC S4 COMPLETE at max_num_batched_tokens=2048 fallback: TTFT matrix: 116116tok 15.48s 7502tok/s needle ok; 221456tok 27.65s 8009 needle ok; 928781tok 136.49s 6805 needle ok; second 928781tok 135.38s 6860 needle ok. Baseline S1 comparisons: 116115tok 44.44s/2613 and 928781tok 244.19s/3804. Thus S4-2048 is much faster at long context despite no larger chunk. driver rc all zero. S4 TTFT artifacts /root/ernie_full/S4/ttft.jsonl.
05:08 UTC S5 READY with PP partition 10,9,9,8,7 and same 2048 fallback: KV 1,948,685 tokens, concurrency 1.86x at 1M (much larger than S4 default partition 1,481,282). Partition verified by DSA counts per rank: rank0=4 lines, rank1=4, rank2=4, rank3=8, rank4=4 (4 lines per DSA layer/TP workers), meaning rank3 has DSA28+35 and rank4 only DSA42 as intended. 1M TTFT in progress.
