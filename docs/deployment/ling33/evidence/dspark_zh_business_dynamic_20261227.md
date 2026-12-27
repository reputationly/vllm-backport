# Chinese business prompt acceptance + dynamic draft schedule (test16, 2026-12-27)

Prompts: 30 **synthetic** Chinese business tasks (office/admin/customer-service/compliance;
not real production traffic, no personal data). temp0, enable_thinking=false,
max_tokens512. Production baseline (model176, no DSpark) and DSpark test16 with
`num_speculative_tokens_per_batch_size=[[1,4,5],[5,8,2]]`, corrected layers
[56,64,72], 1M/0.90, block1152, retention34560.

| conc | production tok/s | DSpark tok/s | ratio | DSpark acceptance incl bonus |
|---:|---:|---:|---:|---:|
| 1 | 31.79 | 62.70 | 1.97x | 2.559 |
| 4 | 85.58 | 142.41 | 1.66x | 2.587 |
| 8 | 133.24 | 187.32 | 1.41x | 2.519 |

Thresholds c4>=1.3x and c8>=1.0x are passed on this set. Production is
block128 vs test16 block1152, so it is an online-baseline rather than exact
same-config comparison. Prompt samples are synthetic and not a replacement
for real business traffic. Completion token sums/wall time used for throughputs;
`prod_zh_business_30_c*.jsonl`, `dspark16_zh_business_30_c*.jsonl`.

test16 six-stage Available KV cache (GiB): PP0 7.35, PP1 3.76, PP2 3.81,
PP3 3.76, PP4 3.81, PP5 4.33 (sum ~26.8 GiB). Total GPU KV cache size
1,198,519 tokens =1.14x 1M. Available-KV memory is lowest on PP1/PP2/PP3/PP4 (~3.8 GiB), but the token-capacity bottleneck is PP5: its page is ~3.8 MiB vs ~2.6 MiB on other stages, so PP5 exhausts token capacity first despite higher available GiB.
