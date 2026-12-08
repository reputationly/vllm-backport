# M3-a-2：第 7 层 DSA 各子模块 vs fp32 参考（2026-12-08）

## 方法

`ernie_ref/layer7_offline.py`：在容器里以 **TP1（64 head，无分片）** 直接构建第 7 层 DSA
（`topk_indices_buffer` / `swa_topk_buffer` 给足形状，`torch.set_default_device("cuda")`），
把 checkpoint 权重按名字灌进参数，然后**直接调用各子模块**，与从 safetensors 独立算出的 fp32 比较。
不经过引擎调度，因此不受 serving 路径 hook 不命中的影响（见 `M3-a2-instrumentation-notes.md`）。

## 结果（tokens=8，bf16 模块 vs fp32 参考）

| 子模块 | max\|d\| | mean\|d\| | rel | 备注 |
|---|---|---|---|---|
| `fused_qkv_a_proj` | 9.63e-04 | 9.55e-05 | 2.7e-3 | `q_a_proj`+`kv_a_proj_with_mqa` 拼接后一次 GEMM |
| `q_a_layernorm` | 1.36e-02 | 1.32e-03 | 4.1e-3 | RMSNorm(eps=1e-6) |
| `q_b_proj` | 1.29e-02 | 9.93e-04 | 2.6e-3 | |
| `kv_a_layernorm` | 1.96e-02 | 2.07e-03 | 4.1e-3 | |
| `o_gate` | 1.45e-02 | 9.67e-04 | 2.6e-3 | `gate_proj[16384,1024]` |
| **`vha`** | 2.57e-02 | 1.41e-03 | 3.7e-3 | **非零随机输入**（此前 profile 样本全 0，作废）|
| **`wo_b`** | 3.89e-03 | 3.84e-04 | 2.5e-3 | `o_proj[4096,16384]` |
| **`rotary_emb`** | 1.70e-03 | 6.58e-05 | 4.3e-3 | 交错(NeoX)配对 + 模块自带 cos/sin cache |

数量级统一在 1e-3，即 bf16 表示的舍入水平。

## 三个真发现（都会影响后续对拍写法）

1. **`vha` 的 TP1 路径依赖 `fold()`**：TP=1 时 forward 用折叠好的 `m = I + V Uᵀ` 缓冲区，
   由 `process_weights_after_loading` 里的 `fold_vha()` 填充。离线直接调用必须先 `layer.vha.fold()`，
   否则 `vha` 退化为恒等，与原公式差 rel 0.73。TP>1 走 `all_reduce(Uᵀo)` 分支，不经 `m`。
2. **vLLM 的 RoPE 是原地修改**：`layer.rotary_emb(pos, q, k)` 会改写输入张量。
   对拍时必须传 `clone()`，否则参考端拿到的是已被旋转过的缓冲（我一开始就踩了这个坑，
   表现为"用模块自带 cache 也对不上"，rel 1.5）。
3. **配对方式是交错(NeoX)而不是前后半**：用模块自带 `cos_sin_cache` 做参考时，
   交错配对 rel 4.3e-3、前后半配对 rel 1.5e0。同时从 cache 反推的频率在低维等于
   **plain theta=8e6**（`[1.0002, 0.6075, 0.3693, 0.2251]` vs plain `[1.0, 0.6085, 0.3703, 0.2253]`），
   即这条路径上 checkpoint 里的 yarn 配置在这些维度并未做插值 —— 我先前手写 YaRN 时把 ramp 权重
   方向搞反了，所以对不上；现在以"应用正确 + cache 频率与 plain theta 一致"两条结论记录。

## 结论

M3-a（内核 + 模块）**通过**：8 个子模块全部在 bf16 舍入量级内与 fp32 一致；
唯一的保留项是 RoPE 的**频率来源**用 cache 反推验证（低维 = plain theta），
而非独立实现 YaRN 全程。

## 下一步

M3-b（indexer top-k）、M3-c（mHC）、M3-d（一个 HCA 层）、M3-e（8 层端到端 + N1–N5）。
