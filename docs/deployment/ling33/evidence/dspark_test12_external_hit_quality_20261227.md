# DSpark + Mooncake external hit + quality re-test (test12, 2026-12-27)

test12 (model196) restarted the exact test11 config with the same
`cache_prefix=ling33-dspark-window-20261227a`, but local prefix cache was empty.

- identical 1M prompt (999,085 tokens, salt dspark-moon-1m-1, needle523917):
  first after restart: TTF6.74s vs 109.8s cold on test11; answer correct;
  `external_prefix_cache_hits_total` 0 ->998784, local prefix_cache_hits stayed0.
  PP5 free after the runs =2115 MiB (all4 GPUs). **Mooncake external hit verified.**
- quality re-test on test12 (same fixed sets, temp0, thinking off, 0 reasoning):
  - IFEval50: prompt-level **84% (42/50)**, instruction-level **88.89%**,
    no errors, all50 stop. (original self-hosted78%; user's additional 4 runs
    of same set:43,43,43,41; 84% is inside that range.)
  - GSM8K100: **97/100**, no errors, all stop (previous self 98/100, official97/100).
  One run only; no clear regression but not a statistical proof.
- Mooncake/quality pass not yet full 541 IFEval, repeat >=3, or full eval/quality.
