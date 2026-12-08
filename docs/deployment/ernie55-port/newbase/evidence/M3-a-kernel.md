# M3-a（第一步）：稀疏 MLA 内核 vs fp32 参考（2026-12-08）

## 目的

先验证最危险的那一段：**稀疏 MLA 内核 + attention sink** 是否与 fp32 数学一致。
它正是本设计里唯一自己改过的代码（fork 分支 `ernie55-dsa-sm80`），也是"静默失效会毁掉精度"的地方。

## 方法与产物

- `ernie_compat/rc5_native.py` 增加 env 门控录制（`ERNIE_DUMP_LAYER7=1`），在
  `impl._forward_bf16_kv` 处落盘**同一次调用**的 `q` / `kv_rows` / `topk` / `sinks` / `out` / `scale`；
  跳过 CUDA graph 捕获期间的调用（D2H 在捕获中非法），并把录制包在 try/except 里，绝不让 dump 影响服务。
- `ernie_ref/kernel_ref.py`：fp32 参考，按内核契约重算
  `scores = (q · kv_rows[topk]) * scale` → 分母加 `exp(sink)` → `out = Σ p·V`（V 取行内前 512 维）。

捕获（llmc01）：
```
q(20, 16, 576)  kv_rows(2699704, 576)  topk(20, 2176)  sinks=(16,)  scale=0.0625
dump = /tmp/dump7/kernel.pt  3.1 GB   （TP4 → 每 rank 16 个 head）
```

## 结果

```
max|diff|=3.100e-02  mean|diff|=2.562e-04  rel_max=3.200e-03   (out_max=9.688)
参考先舍入到 bf16 再比: max|diff|=1.562e-02  mean|diff|=7.010e-05
|out|>0.5 的 13,230 个元素:  max=1.562e-02  max_ULP=2.00  mean_ULP=0.09
sink 效果:      max|with − without| = 9.561e+00
线上 vs 无 sink: max|diff| = 9.561e+00   ⇒ 线上确实施加了 sink
sinks=−inf 与不传 sink 逐元素相等: True
```

判读：
- 有量纲的元素（|out|>0.5）**最大 2 个 bf16 ULP、平均 0.09 ULP**，即差异纯粹是 bf16 表示与累加顺序；
- 全体元素里 `frac>0.5ULP=13.6%` 主要来自近零元素（ULP 尺度极小），不是数学错误；
  这一点在证据里如实保留，不作为"通过"的依据；
- **sink 是活的**：去掉 sink 会让输出最大偏 9.56（相对 out_max 9.69 是 99%），而 `−inf` 与不传完全一致 ——
  语义与 M1 内核实现一致。

## 结论

M3-a 的内核部分 **通过**：fp32 参考与线上内核在有量纲元素上 ≤2 ULP，且 sink 确实生效。

## 下一步

同一层模块级的其余部分（`fused_qkv_a_proj` → `q_a_layernorm` → `o_gate` → `q_b_proj` → RoPE →
`kv_a_layernorm` → `vha` → `sigmoid(gate)` → `wo_b`），用 `layer7.pt` 里的 `hidden_states/positions/out`
做端到端比对；随后是 indexer 的 top-k、mHC、HCA 层。
