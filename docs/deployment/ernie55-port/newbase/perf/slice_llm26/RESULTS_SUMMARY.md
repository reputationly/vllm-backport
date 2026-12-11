# ERNIE-5.5 Slice8 llm26 performance experiment summary

Node: llm26 / 10.0.0.218, 4x A100-PCIe-40GB, TP4 PP1, image 53cc3d2fe4ec.
V5 = ERNIE_VHA_AR_DTYPE=bf16 + ERNIE_INDEXER_SHARDQ=1 + --max-num-batched-tokens 8192.
No NCCL variant was included in V5 because NCCL_MIN_NCHANNELS=8 improved the relevant all-reduce sizes by less than 10%.

## NCCL mean-of-two median latency (ms)

| variant | AR fp32 64MiB | AR bf16 32MiB | AR bf16 16MiB | AR bf16 8MiB | AG int32 4MiB |
|---|---:|---:|---:|---:|---:|
| baseline Ring | 8.726 | 3.889 | 1.998 | 1.086 | 1.122 |
| NCCL_ALGO unset | 8.834 | 3.892 | 2.000 | 1.087 | 1.121 |
| NCCL_ALGO=Tree | 11.511 | 4.377 | 2.378 | 1.363 | invalid usage |
| NCCL_PROTO=Simple | 8.899 | 3.872 | 1.989 | 1.079 | 1.117 |
| NCCL_SHM_USE_CUDA_MEMCPY=1 | 8.906 | 3.862 | 1.995 | 1.094 | 1.120 |
| NCCL_MIN_NCHANNELS=8 | 8.153 | 3.758 | 1.949 | 1.087 | 1.116 |

NCCL_DEBUG baseline: two rings/channels, ring order 0-1-2-3, intra-node transport `SHM/direct`.
Tree all-gather fails by design/configuration: `No algorithm/protocol ... for function AllGather ... NCCL_ALGO was set to Tree`.

## Top-k equivalence

Fixed identical prompt: 14,210 prompt tokens, max_tokens=1, prefix caching disabled.
Seven dumped chunk steps (six x 2048 rows, final 1922 rows after trimming padding).

| comparison | steps | exact positions | exact top-k | mean row Jaccard |
|---|---:|---|---|---:|
| baseline run1 vs baseline run2 | 7/7 | yes, all | yes, all | 1.0 every row-step mean |
| baseline vs ShardQ | 7/7 | yes, all | yes, all | 1.0 every row-step mean |

ShardQ proof: `[ernie-compat] indexer shardq exchange: num_tokens_per_rank=[512, 512, 512, 512]` for 2048-token chunks; V5/8192 logged `[2047, 2048, 2048, 2048]`.

## Cold TTFT

Each cell is TTFT seconds / prefill tokens per second. The 250000 target was run twice.

| variant | target 32768 | target 131072 | target 250000 r1 | target 250000 r2 | TTFT improvement vs V0 |
|---|---|---|---|---|---|
| V0 baseline | 2.41 / 12081 | 11.05 / 10506 | 21.81 / 10154 | 21.70 / 10205 | - |
| V1 VHA bf16 AR | 2.01 / 14475 | 9.03 / 12857 | 19.02 / 11642 | 19.20 / 11534 | 16.6%, 18.3%, 12.8%, 11.5% |
| V2 indexer ShardQ | 2.34 / 12406 | 9.53 / 12181 | 19.28 / 11486 | 19.07 / 11611 | 2.9%, 13.8%, 11.6%, 12.1% |
| V4 max-batch 8192 | 2.28 / 12769 | 9.90 / 11728 | 21.10 / 10496 | 20.69 / 10705 | 5.4%, 10.4%, 3.3%, 4.7% |
| V5 V1+V2+V4 | 1.85 / 15700 | 7.56 / 15367 | 15.26 / 14509 | 15.10 / 14663 | 23.2%, 31.6%, 30.0%, 30.4% |

Prompt tokens were about 29.1k, 116.1k and 221.45k for the three nominal targets.
The 8192-token batch variants reduce KV capacity from 2,817,215 tokens (10.75x concurrency at 262144) to 1,312,510 tokens (5.01x).

## V5 profile

Profiled request: 58,090 prompt tokens, max_tokens=1, TTFT 3.73s. Rank0 trace:
`v5_64k_dp0_pp0_tp0_dcp0_ep0_rank0.1796956239993661947.pt.trace.json.gz`.

Collectives on rank0:

| row | CUDA total | calls |
|---|---:|---:|
| vllm::all_reduce | 1.893 s | 256 |
| ncclDevKernel_AllReduce_bf16_RING | 1.893 s / 1893.467 ms | 256 |
| ncclDevKernel_AllReduce_f32 | absent / 0 ms | 0 |
| ncclDevKernel_AllGather_RING | 28.964 ms | 15 |
| vllm::all_gather | 1.551 ms | 8 |

See `v5_rank0_profiler_top30_raw.txt` for the torch-profiler top-30 rows and `v5_rank0_top30.txt` for a kernel-only parsed top-30 table.
