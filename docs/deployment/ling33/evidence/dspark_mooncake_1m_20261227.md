# DSpark 1M window KV + Mooncake new prefix (test11, 2026-12-27)

test11 (model194) uses code645b64faae, gpu0.90, max_model_len1048576,
block1152, retention34560, PP partition14,12,12,12,12,10, DSpark, and
Mooncake via model176's connector with a **new** cache_prefix
`ling33-dspark-window-20261227a` (MOONCAKE_CONFIG_PATH restored).
It reached ready (running). PP5=newapi-A100-0021: free2127 MiB all4 GPUs.

- 1M needle run1: prompt_tokens999085, TTF109.8s, needle523917 correct.
- identical run2: TTF4.17s, same answer; local prefix_cache_hits_total
  increased by998784, **external_prefix_cache_hits_total stayed0**.
- attempted POST /reset_prefix_cache -> HTTP404 (dev cache route not mounted),
  so could not isolate an external Mooncake hit this way. Subsequent identical
  request again hit local prefix cache (4.17s) and external hits remained0.
- Therefore Mooncake is attached/new prefix loads, but **an external Mooncake
  hit was not yet observed**. To verify, restart with same prefix (local KV
  gone) and send the identical prompt; then check external_prefix_cache_hits_total.
- Quality re-test after Mooncake not run yet.
