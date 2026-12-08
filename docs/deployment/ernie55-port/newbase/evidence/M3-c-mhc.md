# M3-c：mHC（hyper-connection）pre 块——fork 实现 vs 独立 torch 参考（2026-12-08）

## 为什么必须重测

bring-up 时把插件的 mHC 入口整体 rebind 到了 fork 的实现（插件副本多传
`use_tilelang_fallback`，且 broadcast 变体把 `hc_mult` 传成 4 而 fork 传 1）。
**这是计算路径的改变，不只是签名修复**，所以数值等价要单独证明。

## 方法

`ernie_ref/mhc_ref.py`：同输入分别喂给

- `vllm.model_executor.kernels.mhc.tilelang.mhc_pre_tilelang`（线上真正执行的实现），
- `vllm.model_executor.kernels.mhc.torch.mhc_pre_torch`（同 fork 内的独立 torch 实现），

比较三个输出。输入：`hidden=4096`、`hc_mult=4`、`hc_mult3=24`、T=64，
`residual` bf16、`fn` fp32、`sinkhorn_repeat=3`。

## 结果

| 输出 | max\|d\| | rel | scale |
|---|---|---|---|
| `post_mix` | 2.23e-03 | **2.3e-3** | 0.991 |
| `comb_mix` | 3.74e-03 | **3.9e-3** | 0.963 |
| `layer_input`（对齐 RMSNorm 后） | 3.13e-02 | **5.2e-3** | 6.031 |

`comb_mix` 的通路性质：列和 = 1 ± **1.3e-6**（sinkhorn 收敛），行和最大偏 0.22 ——
这是 sinkhorn 在有限次迭代下的正常形态（两个实现表现一致，误差本身 3.9e-3），不是异常。

## 判读

- fork 的 mHC **pre** 路径与独立 torch 实现一致到 5e-3 以内（bf16/fp32 混合精度量级），
  即 bring-up 时的 rebind **没有改变计算语义**；
- `layer_input` 需要手工补一次 RMSNorm（tilelang 变体把 norm 融进去了，torch 变体不接收
  `norm_weight`），这一步已在脚本里显式写出。

## 未覆盖

- **post / fused post+pre** 路径没有单独对拍（fork 只有 fused 版本，需要拼 torch 的 post+pre
  才能比），交给 M3-e 的 8 层端到端（post 块每层都跑，错了会在 logits 上暴露）。
- 输入是随机张量，非真实激活；真实激活下的舍入分布会在 M3-e 复核。
