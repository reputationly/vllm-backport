# Ling DSpark windowed draft KV at 1M / 0.90 (test10, 2026-12-27)

Code: 645b64faae. `LingDraftAttention` previously set only
`inner.impl.decode_sliding_window`; now also sets `inner.sliding_window` to
`config.swa_window_size + config.block_size` (2053) so
`MLAAttention.get_kv_cache_config` uses `SlidingWindowManager`. Regression test:
`test_ling_dspark_kv_cache_allocates_with_sliding_window` (2 passed), lint passed.

Image arm64-sm80-v035-20261227-0408-645b64fa (workflow52054703904).
Test model 193 (`ling33-dspark-test10`), no Mooncake, TP4 PP6,
partition 14,12,12,12,12,10, block1152, retention34560, gpu0.90,
**max_model_len=1048576**. It reached ready. PP5=newapi-A100-0018:
all 4 GPUs free **2127 MiB** after startup (before this fix, 1M at 0.90 failed:
KV required6.0 GiB, only4.23 GiB available with block1152).

Same c1 benchmark (78? prompt tokens82, thinking off, temp0, max_tokens1500):
three requests completed at 51.53 / 48.91 / 52.37 wall tok/s and
53.31 / 50.40 / 54.28 decode tok/s; acceptance length incl bonus
1.904 / 1.775 / 1.906 (accepted/draft 0.904/0.775/0.906).

Pre-window test9 at 524288 (same gpu0.90, same prompt, three runs):
wall51.29/51.38/51.74, decode53.24/53.14/53.61, accept1.836/1.814/1.832.
Mean acceptance moved 1.827 -> 1.862 (no regression within run noise);
speed is flat (mean wall 51.47 ->50.94, decode52.66), one post-window run dipped
below 50 wall while all three decode>=50; the gate was already passed before this
change. c4/c8 after the window change, 1M inference, Mooncake, and quality rerun
were NOT run in this step. No production change; test10 left running for follow-up.

Post-window follow-up (same test10, 1M @0.90, no Mooncake):
- concurrency4: mean decode39.34 tok/s, mean wall35.66, aggregate133.39 tok/s,
  accept/draft0.883, 1.883 tokens/step incl bonus, 1817 drafts.
- concurrency8: mean decode23.62, mean wall22.89, aggregate171.05, accept0.896,
  1.896 tokens/step, 3486 drafts. No regression vs pre-window (40.43/25.35).
- real needle run1: prompt_tokens889988, TTF72.27s, completion7, needle407125 correct.
- real needle run2: prompt_tokens994800, TTF83.07s, completion7, needle523917 correct.
  PP5 free after runs: 2117 MiB. These are not a controlled TTF comparison with
  the old 935615/103.25s baseline (different node/block size/load); only proves
  the 1M path still answers correctly. Mooncake/quality rerun not done.
