# Ling 3.3 quality evaluation set (2026-12-27)

Fixed question sets for a same-prompt official-vs-local comparison:

- `data/gsm8k_100.jsonl`: 100 deterministic samples from the local GSM8K test
  split (`gsm8k-test.arrow`), seed `20261227`, with the final `####` answer as gold.
- `data/ifeval_50.jsonl`: 50 deterministic samples from
  google-research/instruction_following_eval `data/input_data.jsonl`, same seed.
  The strict checker is vendored in `ifeval_ref/instruction_following_eval/`
  (Apache-2.0, fetched 2026-12-27).
- `run_quality_eval.py`: dependency-free runner; sends the same body to both
  endpoints.  `--thinking off|on|default` controls the top-level
  `enable_thinking` field; the model/endpoint/key file are explicit flags.
- `score_quality_eval.py`: GSM8K final-number match and IFEval strict scoring.

IFEval scorer dependencies (versions tested: `absl-py 2.5.1`, `langdetect 1.0.9`,
`immutabledict 4.3.1`, `nltk 3.9.2`). Example:

```bash
python3 -m pip install --target /tmp/ling_eval/pkgs absl-py langdetect immutabledict
python3 - <<'PY'
import nltk
nltk.download("punkt", download_dir="/tmp/ling_eval/nltk_data")
nltk.download("punkt_tab", download_dir="/tmp/ling_eval/nltk_data")
PY
NLTK_DATA=/tmp/ling_eval/nltk_data PYTHONPATH=/tmp/ling_eval/pkgs \
  python3 score_quality_eval.py \
  --dataset ifeval --input data/ifeval_50.jsonl --responses responses.jsonl
```

Sample sizes: first pass 100 GSM8K and 50 IFEval; do not compare accuracies from
different samples or different thinking settings.  Since our endpoint is still
temperature-0 nondeterministic, repeat the same set and report mean/range.

Official endpoint: `https://api.ant-ling.com/v1`, model `Ling-3.3-flash`;
our endpoint: `http://10.0.0.203/v1`, model `ling-3.3-flash` (key from
`/root/.gk` on m).  No official API key is retained in this repo.

- `data/tool_calls_10.jsonl` / `run_tool_eval.py`: ten function-calling cases with full schemas and tolerant expected-argument matchers. `--thinking off` and `--base-url` work the same as the quality runner.
