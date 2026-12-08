# 长上下文 M3：首个 4K 捕获与 indexer 对拍（未达标，原因待查）

## 捕获（已跑通）

| 项 | 值 |
|---|---|
| 节点/容器 | llm21 `m4`，TP4 PP1 切片，`--enforce-eager`，`--max-num-batched-tokens 4096`，util 0.80 |
| 请求 | 6902 token prompt（被切成 4096 + 2806 两块），`usage.prompt_tokens=6902` |
| dump | T=4096（第一块），`indexer_raw=(4096,2048)`、`merged=(4096,2176)` |
| **slot==position 自检** | token 4095 的合并缓冲命中滑窗 **128/128** → 该次 prefill 里 slot 与 position 等价，可以直接比 |

## 对拍结果（**未达标**）

| 参考 | candidate 范围 | Jaccard mean | min | p10 |
|---|---|---|---|---|
| fp32 | s ≤ t（含窗内） | **0.5175** | 0.319 | 0.339 |
| fp32 | s ≤ t−128（去窗） | 0.5648 | 0.330 | 0.354 |
| FP8+Hadamard 模拟 | s ≤ t | 0.5174 | 0.318 | 0.339 |

门槛是 **≥0.98**，现在连 0.6 都不到。

## 判读：这不是"indexer 挑错了"，更可能是我的参考实现与线上实现结构性不一致

- 随机两个 2048 子集在 n≈4000 时的期望 Jaccard ≈ **0.34**；
  实测 0.52 只是略高于随机 —— 说明我的 logits 与线上 logits **相关性很弱**，
  不像"仅量化噪声"那种形态（那种会是 0.95+）。
- 把 FP8/Hadamard 也模拟进去之后数值几乎不变（0.5175 → 0.5174），
  进一步说明差异**不在量化**，而在更上游的量（q/k 的来源或 rope）。

## 下一步调试（按成本排序）

1. **直接从线上 dump indexer 的内部量**：在 `Ernie5_5Indexer.forward` 里记录
   `q`（post-rope、post-hadamard、post-fp8）与 `k`（同）以及 `weights`，
   与我离线重算的同名张量逐元素比 —— 这一步能一次定位是 q、k 还是 weights 错了；
2. 若不便于改插件，则在 compat 里包 `indexer.forward` 记录其**局部变量**
   （需要复制插件的 forward 逻辑，风险较高）；
3. 拿到匹配的 q/k 后，再用同一份 q/k 复算 logits 比 top-k，
   把"参考数学"和"选择逻辑"彻底分开验证。

## 复现

- 驱动：`evidence/lc_driver.py`（启动前等 GPU 干净、节点 IP 探 `/health`、检查 dump 是否含 `indexer_raw`）
- 对拍：`evidence/longctx_indexer.py --quantized --candidate-mode all`
- 捕获物：llm21 `/root/dump_baseline/layer7.pt`
