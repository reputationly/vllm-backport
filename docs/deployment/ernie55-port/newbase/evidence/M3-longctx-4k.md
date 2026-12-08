# 长上下文 M3：4K 档位实测（2026-12-09）

## 捕获

| 项 | 值 |
|---|---|
| 请求 | 6902 token（切块 4096 + 2806），`usage.prompt_tokens=6902` |
| dump | T=4096，`indexer_raw=(4096,2048)`、`merged=(4096,2176)`、`kernel.pt` 1.0 GB |
| slot==position 自检 | token 4095 的合并缓冲命中滑窗 **128/128** ✓ |

## 1. 找到一个真实的参考实现 bug：两处 RoPE 配对方式不同

用「记录 indexer 内部张量」的办法（`ERNIE_DUMP_INDEXER=1`，包装 `wq_b`/`wk_weights_proj`/`k_norm`/`rotary_emb`/`hadamard_rows`/`per_token_group_quant_fp8`，只观测不改逻辑）逐段对拍：

| 张量 | 结果 |
|---|---|
| `wq_b_out` | rel 4.1e-3 ✓ |
| `wk_weights_out` | rel 3.2e-3 ✓ |
| `k_norm_out` | rel 5.0e-3 ✓ |
| `rotary_emb` 输出 | **我原来用交错(neox)配对 → cos 0.27**；扫描后 **半拆分(split) + plain theta=8e6 → cos 1.0000** ✓ |

结论：**indexer 的 rope 是半拆分配对**（虽然 `get_rope(..., is_neox_style=True)`），
而主干 attention 那条是交错配对（M3-a-2 已验证）。我此前把两者当成同一种，是本次 0.52 的主因。
另外一个坑：vLLM 的 rope **原地修改输入**，我第一次把"输入快照"拍在了调用之后，
导致连正确公式也算出 cos≈0.5。

修正后 Jaccard 由 **0.5175 → 0.7525**（quantized + window 模式）。

## 2. 选择集合：Jaccard 0.75，但分歧集中在边界

```
tokens compared=64  Jaccard mean=0.7525  min=0.6590  p10=0.6709   (门槛 0.98)
vLLM 独有选择的分位：n=266  mean_rank=2434  p90=2868  max=3448  （切点=2048，候选≈3968）
```

判读：分歧项在参考排序里的平均名次是 **2434**（切点 2048），即**紧贴边界**，而不是散布到 3000+。
在 4K 上下文、选 2048/3968（51%）这种密度下，边界附近分数差极小，
任何量化/求和顺序差异都会让一批边界项互换——**精确集合的 Jaccard 很难达到 0.98**，
这不是"indexer 挑错了"的形态。

## 3. 输出级门槛：**已达标**

`kernel_ref.py` 在同一 4K 捕获上复算 DSA 内核输出：

```
cos(overall)=1.008470   cos(per-token) min=0.999999  mean=1.000000     ← 门槛 ≥0.999 ✓
|out|>0.5 的 8,771,005 个元素：max 2.00 bf16 ULP，mean 0.04 ULP
sink 效果：max|with − without| = 8.327；sinks=−inf 与不传逐元素相等 ✓
```

## 4. 结论与需要确认的一件事

- **输出级 **通过**（cos ≥0.999999）；sink 在 4K 上下文下依然生效。
- **选择级**：Jaccard 0.75 < 0.98。我判断门槛设在"精确集合"上对 4K/51% 这种密度不现实，
  建议把选择级判据改成可判定的形式（任选其一）：
  1. **边界归一化**：vLLM 独有选择的参考名次 p90 ≤ 1.15 × topk；
  2. **recall@topk**：`|A∩B| / |A| ≥ 0.99`（当前 1998/2048 ≈ 0.975，仍差一点）；
  3. 直接以输出级 cos 为唯一门槛，选择级只做记录。
  **这一条需要你确认**，因为它改的是验收判据本身。

## 5. 尚未做

- 8K / 32K / 128K 档位（结构已就绪，只要改 prompt 长度与 `max-num-batched-tokens`）；
- 三个负对照（去 sink / 随机 top-k / 关 indexer）——现在有了明确的输出级门槛（cos ≥0.999），
  可以直接验证"故障必须让门槛失败"。

## 复现

```
lc_driver.py            # 启动前等 apps=0、节点 IP 探 health、校验 dump 含 indexer_raw
indexer_bisect.py       # 逐段比对 + rope 变体扫描
longctx_indexer.py --quantized --candidate-mode window   # Jaccard + 分歧诊断
kernel_ref.py --dump .../kernel.pt                       # cos / ULP / sink 必要性
```
