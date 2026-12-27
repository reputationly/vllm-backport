# Optimization v2 step 5: TP2×PP12 comparison

Date: 2026-12-27. Same six pinned A100 nodes, same step-3 image
`arm64-sm80-v035-20261227-1226-9654fa0c` / backend
`v035-ling33-20261227-1226-custom`, same Mooncake `kv_both`, DSpark layers
`[56,64,72]`, block1152, retention34560, gpu0.92, `max_num_seqs=8`, and
`max_num_batched_tokens=8192`.

The comparison variables were:

- TP4×PP6 baseline: partition `15,12,12,12,12,9` (model219, test33).
- TP2×PP12 candidate: partition `9,6,6,6,6,6,6,6,6,6,6,3` (model218,
  test32). The uniform `6×12` partition failed at PP11 because 3 target layers
  plus the DSpark draft needed 32.04 GiB weights and left only 1.08 GiB KV
  against 4.17 GiB required for 1M; moving three layers to dense-light PP0
  produced 3,149,459 KV tokens (3.00x 1M).

No code or config change was retained in step 5 itself. The candidate used the
step-3 image. The `No available shared memory broadcast block` messages seen
during TP2 startup (7 lines, all before ready) were caused by EngineCore
waiting inside the `compile_or_warm_up_model` collective RPC while PP10 compiled
Triton kernels; py-spy showed EngineCore in `collective_rpc.get_response` and
the workers in warmup/graph capture. The instance reached ready and emitted no
further such messages during any benchmark. No IPC queue change was needed.

## 1M cold prefill and throughput

Two fresh prompts (967,841 and 968,073 tokens), distinct instance cache
prefixes, all cold:

| topology | prompt tokens | cold TTF (s) | tokens/s | total (s) |
|---|---:|---:|---:|---:|
| TP4×PP6 step3 | 967,841 | 66.83 | 14,482 | 81.20 |
| TP4×PP6 step3 | 968,073 | 67.63 | 14,314 | 77.11 |
| TP4×PP6 same-session | 967,841 | 68.26 | 14,179 | 78.48 |
| TP4×PP6 same-session | 968,073 | 67.11 | 14,426 | 78.44 |
| TP2×PP12 | 967,841 | **55.12** | **17,559** | **69.43** |
| TP2×PP12 | 968,073 | **54.38** | **17,802** | **73.66** |

TP2×PP12 cuts cold 1M TTF by 17.5%–19.6% while total time also improves
because the prefill saving exceeds the slower decode. Capacity rises from
1.75x to 3.00x.

## Multi-length cold TTF

The seven prompts were calibrated once through `/tokenize` and stored in
`step5_cold_ttft_plan.json`; both topologies used identical units and salts.
`bench_cold_ttft_sweep.py` uses fresh salts, `max_tokens=16`, and records
local/external cache counters around every request. Every row had
`cached_tokens=0` and zero local/external cache-hit deltas.

| prompt tokens | TP2×PP12 TTF (s) | TP4×PP6 TTF (s) | TP2 change | TP2 tok/s | TP4 tok/s |
|---:|---:|---:|---:|---:|---:|
| 16,412 | 3.141 | 3.201 | -1.9% | 5,225 | 5,127 |
| 32,785 | 3.818 | 4.179 | -8.6% | 8,588 | 7,846 |
| 65,554 | 5.356 | 6.195 | -13.5% | 12,239 | 10,582 |
| 131,095 | 8.507 | 10.370 | -18.0% | 15,410 | 12,641 |
| 262,145 | 14.950 | 19.126 | -21.8% | 17,535 | 13,707 |
| 524,274 | 28.539 | 36.898 | -22.7% | 18,371 | 14,209 |
| 786,468 | 43.351 | 54.457 | -20.4% | 18,142 | 14,442 |

TP2×PP12 begins to win around 16K and opens an approximately 20% gap from
256K through 1M. For short generation prompts (82 tokens) the relationship
reverses: TP2 first-token latency was 0.676 s versus 0.58 s.

## Short-request generation throughput (82-token prompt, 1500 max tokens)

| workload | metric | TP4×PP6 | TP2×PP12 | TP2 change |
|---|---|---:|---:|---:|
| c1 | aggregate tok/s | 51.15 | 38.41 | -24.9% |
| c1 | mean decode tok/s | 53.40 | 39.55 | -25.9% |
| c1 | TTF (s) | 0.580 | 0.676 | +16.6% |
| c4 | aggregate tok/s | 164.05 | 112.30 | -31.5% |
| c4 | mean decode tok/s | 44.59 | 30.74 | -31.1% |
| c4 | TTF range (s) | 0.546–1.07 | 0.605–0.791 | mixed |
| c8 | aggregate tok/s | 188.46 | 185.72 | -1.5% |
| c8 | mean decode tok/s | 27.90 | 26.93 | -3.5% |
| c8 | TTF range (s) | 0.561 then ~2.955 | 0.611–1.001 | later requests faster |

The TP2 candidate is worse for low-concurrency streaming. DSpark itself is
still effective: TP2 accepted length is 1.945 tokens/draft step at c1 and
1.870 at c4 (TP4: 1.876 and 1.927), so the regression is per-step PP12
latency rather than draft rejection. Step 6 tests whether dynamic draft counts
can reduce that latency. The user reprioritized cold 1M TTF above short-request
decode, but also requires output speed to remain a first-class constraint.

## Capacity, memory, needle and GSM8K

- TP2×PP12 startup: `GPU KV cache size: 3,149,459 tokens`, maximum
  concurrency 3.00x. Startup Available KV from captured driver logs: PP0
  10.46 GiB, PP2 9.44, PP4 8.80, PP6 9.44, PP8 8.80, PP10 9.32 GiB.
- TP2 near-1M needle (963,104 tokens): correct `728465`, TTF 53.89 s.
- TP2 GSM8K first 20: 19/20, matching the TP4 baseline.
- TP2 free-memory sampling during the needle request (20 samples, every 2 s):
  minimum physical free memory was 5 MiB on PP9 GPUs 2/3 of
  `newapi-A100-0021`; all other GPUs stayed at 1,125 MiB or above. PyTorch's
  allocator caches the reused workspace, so this did not OOM at 1M, but 5 MiB
  physical free is not acceptable production headroom. Before production,
  lower `gpu_memory_utilization` or otherwise restore at least 1 GiB headroom
  and re-test concurrent 1M requests.

Evidence files are under `step5_20261227/`: `step5_tp2pp12_*.json`,
`step5_tp4pp6_*.json`, `step5_tp4pp6_base_*.json`, the two length JSONs, the
shared calibration plan, needle output, GPU-memory samples, and scored GSM8K.
