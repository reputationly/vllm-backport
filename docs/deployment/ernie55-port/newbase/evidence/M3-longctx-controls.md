# 长上下文 M3：4K 档位的三个负对照（2026-12-09）

## 先修一个方法论错误

`kernel_ref.py` 把**dump 出来的 top-k 直接当输入**去复算，所以它对"选错位置"是**失明**的：
参考和线上用的是同一份（可能是错的）索引。第一次跑负对照就撞上了这个坑——

```
random_topk   cos(per-token) min=0.999998   ← 看着"通过"，其实是参考跟着错
indexer_off   cos(per-token) min=0.999999   ← 同上
```

（三个故障确实改动了选择：与 baseline 相比 `topk` 有 88–94% 的行不同。）

## 正确做法：用**baseline 的选择**构造参考，去比"故障 run 的输出"

新增 `kernel_cross.py`：参考由 baseline 的 `q/kv_rows/topk/sinks` 计算，
再与各故障 run 的 `out` 比 cos。同一 prompt、同一缓存 → `kv_rows` 一致，可比。

## 结果

| run | cos(per-token) min | mean | 门槛 ≥0.999 |
|---|---|---|---|
| **baseline**（自检） | **0.999999** | 1.000000 | ✅ PASS |
| `sink_off`（sink 全 −inf） | 0.466844 | 0.555882 | ❌ FAIL |
| `random_topk`（随机替换 indexer 选择） | 0.497842 | 0.655584 | ❌ FAIL |
| `indexer_off`（清空 indexer 选择，只留滑窗） | 0.135272 | 0.618991 | ❌ FAIL |

**这正是设计要求的行为**：正确实现过门槛（0.999999），三种故障都过不去。

## 与选择级 Jaccard 的关系

- 输出级（cos）已经能稳定区分"对/错"，且门槛明确；
- 选择级（精确集合 Jaccard = 0.75）在 4K、51% 选择密度下受边界影响很大，
  分歧项在参考里的平均名次 2434（切点 2048）；
- 我建议**以输出级 cos ≥0.999 作为主判据**（已可用、已被负对照验证），
  选择级 Jaccard 作为记录项 + 边界统计。**该判据变更仍需确认。**

## 复现

```
kernel_ref.py   --dump <case>/kernel.pt          # 该 case 自身的 cos（对选择失明）
kernel_cross.py --base k_baseline.pt --cases ... # 对选择敏感的跨 run 比较
```

## 待做

8K / 32K / 128K 档位（同两套脚本，只需改 prompt 长度与 `--max-num-batched-tokens`）。
