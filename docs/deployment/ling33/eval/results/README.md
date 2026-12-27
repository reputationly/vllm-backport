# Local quality baselines (2026-12-27, our endpoint only)

No official-side run was possible: there is no retained Ant Ling API key.  These
are **local baselines only**, not a completion of the official-vs-local task.

Protocol: model `ling-3.3-flash`, gateway `http://10.0.0.203/v1`, temperature 0,
top-level `enable_thinking=false` (0 reasoning tokens in every response), one
sample per question, concurrency 4, no tools.

| run | n | max tokens | finish reasons | result |
|---|---:|---:|---|---|
| GSM8K `*_run1.jsonl` | 100 | 768 | stop 100/100 | **98/100 = 98%** exact final-number match |
| IFEval `*_run1.jsonl` | 50 | 1024 | stop 43, length 7 | prompt 76%, instruction 83.33% (superseded: 7 tasks were truncated) |
| IFEval `*_run1_2048.jsonl` | 50 | 2048 | stop 50/50 | **prompt 78% (39/50), instruction 84.72%** |

GSM8K has two true reasoning errors after checking the content: gsm8k-119 (pred
99076.92 vs gold 95200) and gsm8k-1042 (pred 3.5 vs gold 3).  The other 98
extracted predictions match gold.

Important limits: one sample only; temperature=0 is still nondeterministic
(4/4 different on a short prompt) so a second run can move these numbers; all
thinking is off; the score is not comparable to a thinking-on benchmark.  Official
side numbers must be generated from the same files/parameters once a key is
available.  IFEval `*_run1.jsonl`/`.scored` at max 1024 is retained to document
the truncation reason for the superseding 2048 run.

## Tool-calling local baseline (thinking off, temp0)

`tool_calls_10_t0_off_run1.jsonl`: 10 fixed cases, 10 tool schemas, same
`tool_choice="auto"` on both endpoints, top-level `enable_thinking=false`.
**10/10 passed** (tool name + every required argument matched, including
`set_timer(seconds=1200)`, `convert_units(2.5,kg,lb)` and
`create_reminder(2026-12-28T09:00:00)`).  `name_used=10`, errors=0, finish
reason `tool_calls` for all.  Official side still not run (no API key).

Official comparison results are now in `comparison_20261227.md` (same fixed sets; official key removed after the run).
