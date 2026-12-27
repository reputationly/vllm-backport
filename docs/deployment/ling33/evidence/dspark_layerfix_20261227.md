# DSpark target-layer id fix retest (test13, 2026-12-27)

Adapter on m changed both `target_layer_ids` and
`eagle_aux_hidden_state_layer_ids` to `[56, 64, 72]` (backup
config.55_63_71.json). SpeculativeConfig accepted it and runtime logs show
`Using Eagle3 auxiliary layers from config: (56, 64, 72)`.
New Mooncake cache_prefix `ling33-dspark-layers-20261227b`; test13 (model197)
is 1M/0.90, block1152, retention34560, windowKV, DSpark, no code rebuild.

## Original long-article prompt (same as pre-fix test9/10)

- c1 temp0: wall51.05, decode52.67 tok/s, AL incl bonus **1.898**
  (accepted/draft0.898, 479 drafts) -- same as pre-fix (~1.83-1.91).
- c1 sampling T1/top_p0.95/top_k20: wall56.04/decode57.81 tok/s,
  AL **2.092** (draft479).
- c4 temp0: aggregate136.30 tok/s, AL1.912.
- c8 temp0: aggregate164.28 tok/s, AL1.908.
So on this prompt the id fix did NOT lift AL to ~3.

## Other tasks show high acceptance (suggesting fix is active and valid)

- GSM8K100 temp0 thinking off: correctness **97/100**, counters delta
  drafts5475/accepted22069 -> AL incl bonus **5.031** (official card ~4.616).
- HumanEval first20 prompts (code acceptance only, no correctness scoring):
  drafts586/accepted2705 -> AL **5.616** (official card MBPP/HumanEval ~4.6).
- IFEval50: AL **2.663**, prompt score76%, instruction83.33% this run
  (previous test12 single run84%/88.89%; single-run variation). 0 errors.
- IFEval/GSM results files: layerfix_test13_ifeval_50_t0_off.jsonl,
  layerfix_test13_gsm8k_100_t0_off.jsonl, code20 counterpart.

## Status / next

The layer-id fix is real and probably correct: math/code acceptance now matches
or exceeds the model-card range. The original long-form prompt remains ~1.9
(temp0), ~2.09 (T1) -- still below the general-chat 3.1-3.33 range. Could be
prompt-distribution specific or a remaining bug; **no layer-by-layer reference
comparison yet**. 1M/external-hit acceptance after the id fix, no-DSpark c4/c8
baseline, capacity, and complete IFEval541x3 remain pending. test13 left running.

## Additional results (same round)

- 1M-windowed DSpark test13 capacity from startup log:
  `Available KV cache memory: 7.3 GiB`, `GPU KV cache size: 1,189,276 tokens`,
  `Maximum concurrency for 1,048,576 tokens/request: 1.13x`.
- No-DSpark production baseline (same model/hardware, original prompt, temp0;
  production uses block128 not block1152, so not an exact same-config control):
  c4 aggregate92.06 tok/s, c8 aggregate160.70 tok/s. DSpark at c4 was136.30,
  c8 was164.28 in this same prompt. That suggests c4 benefit (~1.48x) but c8
  only ~1.02x, close to parity -> high-concurrency value unclear.
- Constructor-level test `test_ling_draft_attention_sets_window_for_cache_allocation`
  plus cross-window eviction/reuse test
  `test_ling_dspark_window_crossing_keeps_live_tail_and_reuses_freed_head` added;
  both pass. The cross-window test drives 1152 blocks past the 2053 window,
  checks old head eviction, live tail retained, and freed head reused.
- Still not done: 1M/external-hit acceptance after layer fix, exact same-config
  no-DSpark control, full IFEval541x3, and per-layer reference comparison.

## 1M long-answer acceptance and exact no-DSpark baseline (follow-up)

- Cold 1M-ish long prompt (salt dspark-layer-1m-a, max_tokens800):
  prompt923490, completion800 (length), TTFT99.87s, total114.95s,
  accepted/draft1.018, **AL 2.018** (396 drafts).
- After restart with the same prefix b (local cache empty), identical prompt:
  external_prefix_cache_hits_total increased by922752, TTFT6.83s, total21.74s,
  completion800, accepted/draft1.043, **AL2.043** (391 drafts). So Mooncake
  hit works for the layer-fixed model but acceptance stays ~2.0.
- Exact same-config no-DSpark baseline (test baseline model199: same image,
  block1152, gpu0.90, maxlen1M, retention34560, Mooncake prefix c; only no
  speculative config):
  c4 aggregate90.58 tok/s (mean wall23.11, mean decode23.62);
  c8 aggregate176.26 tok/s (mean wall24.05, mean decode24.89).
  Compare DSpark layer-fixed: c4 136.30 (1.50x), c8 164.28 (0.93x).
  **High-concurrency c8 is slower with DSpark; c4 helps on this prompt.**
- Still unresolved: original/long-form acceptance ~1.9-2.1 not ~3 despite
  corrected layers and high GSM8K5.03/HumanEval5.62; no per-layer reference
  comparison done. Full IFEval541x3 not done.

## Reference comparison: SGLang Ling DSpark capture semantics

Checked sgl-project/sglang `python/sglang/srt/models/bailing_moe_v3.py`
(`set_dspark_layers_to_capture`, forward loop near DSpark aux capture) and
`layers/layer_boundary/residual/batch.py` final_norm:
- SGLang uses raw target layer ids and captures after layer i runs. The comment
  explicitly says no +1 is applied for DSpark (unlike DFlash convention).
- For intermediate layers, captured_last_layer_outputs is handed to the next
  layer; for the last layer (71), final_norm captures the final
  hidden_states+residual **before** applying the model's final RMSNorm.
- vLLM uses capture-before-layer ids: [56,64,72] yields the hidden_states from
  layers 55,63,71 after residual add, and for 72 (last) before final norm.
  This is the same tensor and order as SGLang's [55,63,71].
- So the layer-id fix and capture point now match the reference; the remaining
  long-form acceptance ~1.9-2.1 vs GSM/HumanEval 5.0-5.6 is NOT explained by
  these two. No tensor-level cross-implementation comparison performed.


Additional confirmation: SGLang residual/access.py `final_norm_pair` calls
`hidden_states, residual = norm(hidden_states, residual)` then `capture(residual)`.
The doc says capture gets the same updated residual (pre-normalization, with
fused add/norm rounding order). This matches vLLM's `hidden_states + residual`
captured before `self.norm` for aux id72 (layer71). Thus the layer index and
capture tensor semantics are aligned between the two implementations.

## Alpaca-distribution check (test15, corrected layers, official sampling)

20 random Alpaca prompts from tatsu-lab/alpaca (seed20261227), 512 max
tokens, temp1.0/top_p0.95/top_k20 (the model-card sampling frame):
drafts878, draft_tokens4390, accepted1664 -> **acceptance length incl bonus
2.895**. Model card reports Alpaca 3.103 (and general-chat 3.10-3.33).
This is much closer than the long-article prompt (~1.9-2.09) and supports
prompt-distribution as the explanation for that lower number, not a known
remaining layer/capture bug. One 20-prompt sample at temp1; not a full
805-prompt reproduction. No production change; test15 deleted.
