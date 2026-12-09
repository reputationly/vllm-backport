# P0 校准：噪声底实测——Qwen 32B vs ERNIE 的同法对比（2026-12-09）

## 目的

`P0-chunk-invariance.md` 里 ERNIE 换 chunk 大小后 mean|Δ logprob| = 0.0908、59% token >0.05。
"这算 bug 还是 bf16 舍入？"需要一个**已知正确实现**的基准。本节就是那个基准。

## 做法（两边完全同样的测量）

| 项 | Qwen（基准） | ERNIE（被测）|
|---|---|---|
| 模型 | `DeepSeek-R1-Distill-Qwen-32B`（稠密 32B，上游标准路径）| ERNIE-5.5 8 层切片 |
| 拓扑 | TP4，`--max-model-len 16384`，util 0.85 | TP4，同上（切片）|
| 对比 | 同一 prompt、只改 `--max-num-batched-tokens` 2048 vs 4096 | 同 |
| 指标 | `prompt_logprobs` 逐 token 比较 | 同 |

## 结果

| 指标 | Qwen 32B（基准） | ERNIE 切片 | 倍数 |
|---|---|---|---|
| token 数 | 13,202 | 12,403 | — |
| **mean\|Δ\|** | **1.3894e-04** | **9.0803e-02** | **~650×** |
| max\|Δ\| | 2.55e-01（孤立点）| 1.55e+00 | ~6× |
| **frac(\|Δ\|>0.05)** | **0.08%** | **59.2%** | **~740×** |
| frac(\|Δ\|>0.2) | 0.01% | ~10% | ~1000× |

Qwen 的分箱（每 2048 token）：mean 从 7.5e-04（首块边界）降到 1e-05，末块回到 1.5e-04 ——
**只在序列首尾有轻微边界效应，中间几乎为零**。

## 结论

1. **bf16 下"换 chunk 大小"的正常差异是 mean ≈1e-4、超过 0.05 的 token <0.1%**；
2. ERNIE 的 9.1e-2 / 59% 比这个基准高 **约 650–740 倍**，且分布**均匀铺满整段**（不是首尾边界效应）——
   **这是异常，不是舍入**；
3. 因此 `P0-chunk-invariance.md` 的判定可以从 "inconclusive" **升级为"确认异常"**：
   ERNIE 在分块 prefill 下的结果依赖 batch 组成，而正确实现的模型不会。

## 下一步（已开始）

按层定位：在第 7 层（DSA）的输入/输出上做 dump，两种 batch 尺寸各一份，
比较**同一些 token**（两份 dump 的交集，如 12288+）：

- 若第 7 层的**输入**（= 前 6 个 HCA 层的输出）就已经不同 → 分叉在 HCA 路径；
- 若输入相同、输出不同 → 分叉在 DSA 层（indexer / merge_swa_topk / sink）。

## 复现

```
bash launch_qwen.sh <max_num_batched_tokens> <port>     # 已知正确模型基准
python3 chunk_compare_generic.py qwen32 <ipA> <portA> <ipB> <portB> 400
```
