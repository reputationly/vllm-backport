# M3-b：Lightning indexer 的数学与 top-k 稳定性（2026-12-08）

## 方法

`ernie_ref/indexer_ref.py`：与 M3-a-2 相同的离线方式（TP1 构建第 7 层 DSA，直接调子模块），
校验三件事：

1. **投影/归一化栈**能否用 checkpoint 权重在 fp32 下重算出来；
2. **Hadamard** 是否正交（正交则 fp32 logits 不变，量化误差才是唯一扰动来源）；
3. **FP8 ue8m0 量化对 top-k 的影响**（用 vLLM 自己的 `per_token_group_quant_fp8` 模拟）。

indexer 自己的 `indexer_op` 需要引擎 forward context（`get_forward_context()` 断言），
离线跑不了；它的选择结果由 M3-e 端到端覆盖，这里只定位"选谁"的数学。

## 结果（T=256, head_dim=128, n_head=64, topk=2048, window=128）

| 检查 | 结果 |
|---|---|
| `indexer.wq_b`（1024→8192） | rel **2.2e-3** |
| `indexer.wk_weights_proj`（合并 wk+weights_proj） | rel **2.4e-3** |
| `indexer.k_norm`（LayerNorm 128, eps 1e-6，含 bias） | rel **2.7e-3** |
| Hadamard：范数守恒 | 偏差 **5.5e-4** |
| Hadamard：内积守恒（正交性） | 漂移 **1.1e-3** |
| **fp32 vs FP8 的 top-2048 Jaccard** | **1.0000**（127 个 token，min 也是 1.0）|
| FP8 引起的 logit 偏差 | max 0.145（logit 尺度 4.2，约 3.4%）|

判读：
- 三个投影/归一化子模块的误差都在 bf16 舍入量级（1e-3）；
- Hadamard 保持范数与内积（1e-3 内），因此它对 fp32 logits 没有影响，这与插件注释
  "hadacore transform is orthonormal" 一致；
- **量化把 logits 改了 3.4%，但没有改变任何一个 token 的 top-2048 集合**（Jaccard=1.0）。
  说明在当前权重量级下 indexer 的选择对 FP8 不敏感，也解释了为什么 SM80 上用 FP8 indexer cache 可行。

## 未覆盖 / 交给后续

- `indexer_op`（写 k cache + Triton MQA logits + top-k）本身没有离线跑，靠 M3-e 端到端；
- 样本是随机 hidden states（非真实语料），选择稳定性在真实语料上可能略低，M3-e 会用真实 prompt。

## ⚠️ 更正（2026-12-09）：这次的 Jaccard=1.0 是**空转结果**

本文件的测量用 T=256，而 `index_topk=2048` —— **候选位置比 k 还少，top-2048 等于全选**，
所以"fp32 与 FP8 的 Jaccard = 1.0"是必然的，**不能说明 indexer 的选择正确**。
同一问题也影响负对照：prompt 只有 458 token < 2048，`indexer_off` 只是把全选变成"全选里去掉
非窗内的部分"，只能证明该通路接上了，不能证明它挑得对。

**正确的做法**（未做）：用 ≥ 8K/32K/128K 的输入让 T 远大于 2048，再比 top-k 集合；
门槛 Jaccard ≥ 0.98，并要求"去 sink / 随机 top-k / 关 indexer"三种故障能把这个门槛打破。

这一条已记入 `REPORT.md` 的未闭合项（长上下文 M3）。
