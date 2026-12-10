# P3：5 台 1M 冷请求，与现网 DeepSeek-V4.1-Flash 对比（2026-12-10）

## ERNIE 5 台（TP4×PP5，20 卡，INT8，`pp5_rank.sh`，`--max-model-len=-1`）

`max_model_len` 自动适配为完整 1,048,576；KV **1,479,535 tokens**（1M 并发 1.41×）。

| prompt tokens | TTFT | prefill tok/s | TPOT | needle |
|---|---|---|---|---|
| 31,917 | 5.2 s | 6,138 | 29.9 ms | ✓ |
| 127,585 | 19.2 s | 6,643 | 30.2 ms | ✓ |
| 256,885 | 41.8 s | 6,139 | 30.4 ms | ✓ |
| 513,754 | 101.2 s | 5,077 | 30.4 ms | ✓ |
| 1,009,753 | 287.7 s | 3,510 | 32.3 ms | ✓ |
| 1,009,755 | 280.3 s | 3,602 | 31.7 ms | ✓ |

（先用 32K/128K 各一条预热；首条 32K 含编译，31.8 s。）

## 现网 DeepSeek-V4.1-Flash（TP8×PP3，48 卡，同一脚本，唯一前缀冷请求）

| prompt tokens | TTFT | prefill tok/s | TPOT |
|---|---|---|---|
| 256,891 | 12.5 s | 20,563 | 20.3 ms |
| 1,009,761 | 51.0 s | 19,797 | 24.4 ms |

## 拆解

按 `TTFT = a·n + b·n²`（n 以百万 token 计）拟合 ERNIE：
- 4 台：a≈146 s、b≈168 s（四点全部吻合到 ±1 s）；
- 5 台：a≈110 s、b≈170 s。

即 1M 时约 110–146 s 是随长度线性增长的部分（MoE/GEMM 等），约 170 s 是随长度平方增长的部分，
且平方项与 PP 段数无关。DSV4.1 从 256K 到 1M 基本线性（20.6K → 19.8K tok/s）。

平方项的候选来源（推断，未用 profiler 证实）：DSA indexer 在 6 个 DSA 层上对**未压缩**全序列打分
（64 头 × 128 维，`ReplicatedLinear`，TP 内每个 rank 重复计算全部），1M 时约 5×10¹⁶ FLOPs/卡，
按 A100 bf16 峰值算下限约 160 s，与实测 170 s 同量级。基座里的 prefill 查询分片（ShardQ）只在
FlashMLA/FlashInfer 稀疏后端实现，ERNIE 用的 Triton 稀疏后端没有。
