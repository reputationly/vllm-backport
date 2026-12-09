# P0：分块 prefill 不变性实验——**发现真实缺陷**（2026-12-09）

## 结论先说

**同一 prompt、同一模型、同一权重，只改 `--max-num-batched-tokens`，prompt logprobs 就变了。**
这不是参考实现的问题，也不是数值噪声——三项对照实验把这两条都排除了。

## 实验（8 层切片，TP4，`--enforce-eager`，同一台机器组三台节点各起一个配置）

prompt：`FILLER × 400` = **12,403 token**；取 `prompt_logprobs` 逐 token 比较。

| 配置 | 节点 / 端口 |
|---|---|
| `--max-num-batched-tokens 2048`（→ 7 块）| llm21:19910 |
| `--max-num-batched-tokens 4096`（→ 4 块）| llm26:19911 |
| `--max-num-batched-tokens 8192` | llm45 —— **起不来**（`No available memory for the cache blocks`）|

## 结果

### 主实验：2048 vs 4096

```
n=12403  max|d|=1.5532e+00  mean|d|=9.0803e-02   tokens with |d|>0.05 = 7340 (59.2%)
窗口化：每 2048 token 一段，mean|d| 都在 0.086–0.093，frac>0.05 都在 55–60%
第一个 |d|>0.05 的 token：8
最后 32 个 token：max|d|=5.08e-01  mean|d|=8.36e-02  15/32 超阈值
```

### 三个对照（关键）

| 对照 | 结果 | 排除什么 |
|---|---|---|
| **A. 同配置、同 prompt、连发两次** | **max\|d\| = 0.0000**（逐位相同）| 排除采样/推理不确定性 |
| **B. 单块输入（1801 token）跨两个配置** | **max\|d\| = 0.0000** | 排除"batch 容量不同导致 GEMM 形状不同"的数值差异 |
| **C. 12K 输入的最后 32 token** | max\|d\| = 0.51、15/32 超阈值 | 缺陷出现在**跨块**的路径上 |

A 和 B 都是 **0**，说明引擎确定、单块结果与 batch 容量无关；而 C 显示 12K 时结果显著不同
→ **问题就在分块 prefill 的跨块路径上**（KV 读取、indexer cache 或 HCA compressor 的跨块状态）。

## 与 needle 结果互相印证

同一套部署：needle 8K **3/3**、32K **1/3**、60K **0/3（空回答）**。
8K 以内不触发分块（或只触发少量块），32K 起跨块路径暴露 → 与本次实验一致。

## 影响与当前口径

- **在缺陷修复前，ERNIE 不能宣称支持 64K 上下文；只能按 8K 级别使用。**
- 之前 `AB-quality.md` / `REPORT §4e` 里"移植修复了长上下文能力"的说法**降级**为
  "修复了 8K 检索；32K 以上仍未达标"。
- `M3-longctx-14k-wip.md` 里事先定的判别规则（"4K 回归通过 → 14K 偏差是分块场景的真实问题"）
  当时没有被执行；现在按该规则执行，结论正是"分块场景的真实问题"。

## 下一步定位（按成本）

1. 用同一对照法定位到**层**：切片里第 7 层是 DSA，其余是 HCA。分别 dump 第 7 层输入/输出与
   某一 HCA 层输出，比较 2048 vs 4096 两个配置在**同一 token** 上的差异，看谁先分叉；
2. 若 HCA 先分叉 → 查 compressor 的跨块状态与 YaRN 参数（`compress_rope_theta=160000`、
   factor 16、original 65536），插件 `config.py:186-189` 写明这是 HCA-only；
3. 若 DSA 先分叉 → 查 indexer cache 与 `merge_swa_topk` 在块间的位置/窗口处理。

## 复现

```
bash launch_chunk_test.sh <max_num_batched_tokens> <port>   # 每个配置一台节点
python3 chunk_compare.py 400        # 主实验（逐 token 比较）
python3 chunk_control.py            # 三个对照 A/B/C
```
