# Official vs self-hosted quality comparison (2026-12-27, sample only)

Conditions: same fixed question files, same text, temperature=0, top-level
`enable_thinking=false`, 0 reasoning tokens in every response, same tool schemas.
Our endpoint is on the internal A100 vLLM (12-27 instance 2601); official is
`https://api.ant-ling.com/v1`, model `Ling-3.3-flash`.  Both sides were run over
the public/internal network respectively; this is not a hardware benchmark.

| Task | self-hosted | official | notes |
|---|---:|---:|---|
| GSM8K 100 | **98/100 (98%)** | **97/100 (97%)** | self max_tokens 768, official 1024 (official 768 run had 1 truncated answer); official two valid runs both 97 but wrong IDs differ |
| IFEval 50 strict | prompt **78% (39/50)**, instruction **84.72% (61/72)** | prompt **86% (43/50)**, instruction **90.28% (65/72)** | both 2048 cap; one official response hit length but still satisfied its check |
| Tool calls 10 | **10/10** | **10/10** | official first concurrency-2 run got two HTTP 429; sequential retry 10/10, no model failures |

GSM8K wrong answers (checked content):

- Both: `gsm8k-119` (gold 95200, predicted 99076.92), `gsm8k-1042` (gold 3,
  predicted 3.5).
- Official extra in the 1024 run: `gsm8k-623` (gold 8, prediction 4).
- Official 768 run instead missed `gsm8k-1105` (gold 40, prediction 10); after
  1024 retry it got 1105 and missed 623.  That run-to-run difference also shows
  official temperature=0 is not perfect on these longer generated answers.
- Our earlier 98/100 run was one sample; do not treat 1-point difference as
  meaningful.

Mean request latency during evaluation (4 concurrent, client wall clock):
GSM8K self 12.5s vs official 1.5s; IFEval self 20.0s vs official 3.25s.
Official is much faster on these short-output reasoning tasks, but our runs use
internal network and official public network; load/version not controlled.

Results files:

- self: `gsm8k_100_t0_off_run1.jsonl`, `ifeval_50_t0_off_run1_2048.jsonl`,
  `tool_calls_10_t0_off_run1.jsonl`.
- official: `official_gsm8k_100_t0_off_run1_1024_seq.jsonl` (valid run),
  `official_gsm8k_100_t0_off_run1_768.jsonl` (earlier run),
  `official_ifeval_50_t0_off_run1_2048.jsonl`,
  `official_tool_calls_10_t0_off_run1_retry.jsonl`;
  first official tool run with concurrency 2 got two 429s and is retained as
  `..._429rate.jsonl` only as an API-limit record.
