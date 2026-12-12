# Unified A100 image A/B (2026-12-12)

Image: `crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-backport:arm64-sm80-unified-rc5base-20261212-0aa9575a`
(digest `sha256:4413c3019d6fda6d94b43a3c79a56c13d54969e9092c8931edfcaeca0bc29c6c`), built from master `0aa9575a68`
(rc5 fixes + qwen4 batch + ERNIE in-tree) on base `arm64-sm80-base-rc5-0ba926a0`. GPUStack backend version: `unified-rc5base-custom`.

Harness: `run_iq2.sh` / `run_iq_dsv.sh` (lp, long_lp, gsm8k_chat, bench.py). `compare.py REF CAND` prints the summary.

## Prod (old image) vs unified, same harness

| model | GSM8K prod -> unified | 1M TTFT s prod -> unified | notes |
|---|---|---|---|
| DeepSeek-V4.1 | 1281 -> 1281 / 1319 (non-thinking, top-level `thinking: disabled`) | 49.8/49.0 -> 51.3/49.0 | needle 12/12 both; long-text PPL within noise |
| GLM-5.3 w4a16 | 491 -> 491 / 500 | 131/117 -> 133/117 | long PPL within 0.1% |
| qwen4 | 486 -> 486 | 112/111 -> 109/109 | PPL +-0.3% |
| qwen3.8 | 488 -> 488 | see same-node table | prod measured under user load |
| M3.1 | 479 -> 484 | see same-node table | prompt-logprob PPL unusable for M3.1 |

Same-node old vs unified (`perfab_*`, pinned GPUs):
- M3.1: 1M 109.0/111.1 -> 107.8/107.8 s; 100k 10.6 -> 10.5 s; decode unchanged.
- qwen3.8: old run1 52.5/52.5, old run2 53.6 s; unified 55.7/53.9 s (within restart-to-restart noise); 100k 4.9-5.7 old vs 5.1-5.5 unified.

## ERNIE in-tree (unified image) vs plugin overlay (`ernie_intree/`)
- W1 baseline vs V1: prompt logprobs, 12K/36K long-text logprobs and greedy outputs bit-identical; GSM8K 196/200 (same wrong set); 1M TTFT 243.0 s (245.4).
- W5 (DSpark k=3 + ShardQ + PP 10,9,9,9,6) vs V5: long-text and greedy bit-identical, same KV capacity (1,662,077), DSpark per-position acceptance identical at c=1, 1M TTFT 164.3 s (164.5). c=8 TPOT varies 44-60 ms run to run on one server.

## External DBO cluster (upstream nightly 3d7020db + their patches) vs prod DeepSeek-V4.1 (`dbo_env/`, `prod_nothink/`)
- GSM8K 1319: DBO 1280, prod 1281; 36 shared wrong items.
- Needle 32k-1M 12/12 both; GSM8K-50 0.98 both.
- Long-text PPL: DBO +0.09% (12K) / +0.5% (36K) vs prod; prod run-to-run 0.4% / 0.2%.
- 1M TTFT: DBO 35.1/32.9 s, prod 49.8/49.0 s. Decode TPOT DBO 14.75 ms (no spec), prod 5.5 ms (DSpark).
- Our DeepSeek vendor profile drops `chat_template_kwargs`; disable thinking with `thinking: {"type": "disabled"}` or `reasoning_effort: "none"`.

## NCCL GID auto-selection
Reproduced a RoCE GID hole on llm23 mlx5_1 (IPv4 RoCEv2 moved to index 5). With `NCCL_IB_GID_INDEX=3`: `ibv_modify_qp failed with 61/22`. Without it: NCCL picked index 5 on llm23 and 3 on llm27, all-reduce 19.3 GB/s (same as healthy). Table restored afterwards.

## Fork delta vs upstream v0.35.0 (`fork_delta_vs_v0.35.0.txt`)
Files changed by the fork since upstream `8c5ffad660`: 234. IN_UPSTREAM 18, FORK_NEW 39 (ERNIE 15), UPSTREAM_UNTOUCHED 127 (reapply cleanly), BOTH_CHANGED 50 (manual merge).
