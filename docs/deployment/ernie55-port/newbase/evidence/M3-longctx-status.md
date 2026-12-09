# 长上下文 M3：4K 通过、14K 参考发散（2026-12-09）

## 已完成

| 项 | 结果 |
|---|---|
| 4K 档（prompt 6902，chunk 2816）输出级门槛 | `|out|>0.5` 元素 **≤2 bf16 ULP**，cos per-token **0.999999** ✅ |
| 4K 档三个负对照 | sink 0.467 / 随机 top-k 0.498 / 关 indexer 0.135，**全部 FAIL** ✅ |
| 新 dump 路径（只拷被选中行）回归 4K | 仍 ≤2 ULP ✅（说明行裁剪本身没问题）|
| 老镜像分发 | `docker save | zstd -3` → **11.2 GB** 落 NFS，llm26/llm45/llm59/llmc01 全部 `docker load` 成功 ✅ |

## 14K 档：参考实现发散（未解决）

- prompt 14,252 token（切成 2048 块），dump 最后一块 T=1964；
- 输出级 cos **min 0.303 / mean 0.517**（FAIL）；去掉 sink 后 0.328/0.533 → **与 sink 无关**；
- dump 里 `topk` 100% 有效、`kv_unique` 14,252 行，但 **`topk.max() = 627,759`**
  → 说明这一档的 KV 行索引带 **packed page 的块步长**（14K token 却出现 62 万的行号），
  我在参考里"按线性行号 gather"的假设只在 4K 那档成立。

**下一步（已定位方向）**：核对 `flat_kv_row_view` 的语义（行号 = block×stride + offset？），
dump 时必须用**同一个 strided 视图**去取行、并在参考里用同一映射还原，而不是拿线性下标去 gather。

## 结论

- 4K 档可判：输出级 PASS、负对照 FAIL；
- 8K/32K/128K 目前**没有可信数据**：单块 prefill 在 4×40G 上放不下（实测边界 4096 token），
  分块后需要先解决上面的行映射问题。

## 与计划的取舍

扩档还卡一个参考实现的行映射问题，而**整模型质量 A/B（立项要回答"是不是变笨了"）和 M5 还没开始**。
老镜像已经分发到位，下一轮建议直接转去做质量与 E8 的 A/B，长上下文高档位在拿到行映射修法后再补。

## 补充（第 12 轮）：两个数据点把范围缩小了

| 捕获 | prompt | dump 行数 | kv 行号上限 | 新格式(`kv_unique`) | 结果 |
|---|---|---|---|---|---|
| `k_4knew.pt` | 6902 | 2816 | 线性（~7K）| ✅ | **≤2 ULP 通过** |
| `k_14k2.pt` | 14252 | 1964 | **627,759**（packed page 步长）| ✅ | **cos 0.30–0.53，全 token 均匀失败** |

逐 token 看 14K 那例：`frac<0.99 = 1.0`（1964/1964 全部不达标），cos 在 0.30–0.67 之间**均匀分布**，
首尾 token 没有差别 —— 这不是边界效应，而是**系统性数据不匹配**。

已排除：

- 行裁剪 + 重映射本身（4K 用同一份新格式通过）；
- sink（去掉 sink 后 cos 0.33，无改善）；
- KV split 合并路径（按 `_choose_num_kv_splits`：T=1964、4 head groups →
  `baseline*occupancy ≥ sm_count` → **返回 1**，走单趟）。

剩下的怀疑点（下一步按序验证）：

1. `flat_kv_row_view` 的 `block_stride_rows` 在 14K 配置下与 kernel 实际使用的视图不一致
   （源码注释明确 `block_stride_rows` 可能大于 `block_size`，块间行不会被索引）；
   验证方法：把 `block_stride_rows` 一并 dump 出来，与 `topk` 里相邻块的跳变间隔比对；
2. 14K 时 `kv_rows` 视图覆盖的行数与 `topk` 上界不匹配（`num_rows` 截断导致越界行取到邻近数据）；
3. kernel 在长前缀下用了另一条 KV 布局（如 fp8 分页与 bf16 混排），dump 取到了错的那一半。
