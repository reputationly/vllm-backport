# M3-d：一个 HCA 层（第 6 层）vs fp32 参考（2026-12-08）

## 方法

`ernie_ref/hca_ref.py`：TP1 离线构建 `Ernie5_5HCA_Ampere`（第 6 层），按显式映射把 checkpoint
权重灌进参数（HCA 在 SM8x 上用的是 DSV4 命名，见下），再逐个子模块与"从 checkpoint 独立算出的 fp32"比较。

**checkpoint → 模型名映射**（HCA 的关键，也是老审计"三个参数无来源"的答案）：

| checkpoint | 模型参数 |
|---|---|
| `linear_q_down_proj.weight` (1024,4096) | `fused_wqa_wkv.weight[0:1024]` |
| `linear_kv_proj.weight` (512,4096) | `fused_wqa_wkv.weight[1024:1536]` |
| `q_layernorm.weight` / `kv_layernorm.weight` | `q_norm.weight` / `kv_norm.weight` |
| `linear_q_up_proj.weight` (32768,1024) | `wq_b.weight` |
| `linear_o_group_proj`（**无 `.weight` 后缀**）| `wo_a.weight` |
| `o_proj.weight` (4096,8192) | `wo_b.weight` |
| `gate_proj.weight` (8192,1024) | `o_gate.weight` |
| `vha_postmix_U/V` | `vha.U/V` |
| `core_attention.attn_sink` (64,) | `attn_sink` |

## 结果（T=8，bf16 模块 vs fp32 参考）

| 子模块 | max\|d\| | rel |
|---|---|---|
| `fused_wqa_wkv` | 9.35e-04 | **3.1e-3** |
| `q_norm` | 1.77e-02 | **3.7e-3** |
| `kv_norm` | 2.31e-02 | **4.5e-3** |
| `wq_b` | 2.63e-02 | **2.3e-3** |
| `o_gate` | 1.56e-02 | **2.9e-3** |
| `vha`（head_dim 64） | 2.00e-02 | **4.5e-3** |
| `wo_a`（分组：每组吃完整 4096 输入） | 1.94e-03 | **2.4e-3** |
| `wo_b` | 1.95e-03 | **2.1e-3** |
| `attn_sink` | **0.0** | 逐位相同 |

## inverse RoPE：只做一次（源码 + 本层行为）

- `DeepseekV4AmpereMLAAttention` 不覆写 `_o_proj`，继承 `DeepseekV4ROCMAiterMLAAttention._o_proj`；
  该函数在 SM8x 走 bf16 分支 `rocm_inv_rope_einsum(o, positions, rope_head_dim) → wo_a → wo_b`，
  即逆旋转**在 `_o_proj` 内一次**；chip 注释明确 SM8x 不会再走 `fused_inv_rope_fp8_quant`；
- compat 的覆写是 `return super()._o_proj(self.vha(o), positions)`，只在**之前**插入 VHA、不引入旋转；
- VHA 只沿 head 轴混合、逆旋转按位置对每个 head 相同，两者可线性交换，顺序等价。

经验性复核（构造"转两次"的对照）随 M3-e 的 8 层端到端一起做。

## 尚未覆盖

`compressor`（HCA 的压缩分支）与 attn/compressor 的真实前向需要 KV cache 与 metadata，
离线不跑；由 M3-e 端到端覆盖。
