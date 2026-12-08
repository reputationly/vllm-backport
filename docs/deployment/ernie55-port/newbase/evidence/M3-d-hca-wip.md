# M3-d（进行中）：HCA 层的参数形态与 inverse RoPE 归属（2026-12-08）

## 已确认：HCA 层在 SM8x 上跑的是哪些参数

`A.select_ernie5_5_hca_cls("fp8")` → `Ernie5_5HCA_Ampere`，
MRO：`Ernie5_5HCA_Ampere → Ernie5_5HCAAttentionMixin → DeepseekV4AmpereMLAAttention
→ DeepseekV4ROCMAiterMLAAttention`。

构建出的第 6 层参数（TP1）：

```
attn_sink (64,)              fused_wqa_wkv.weight (1536, 4096)   q_norm.weight (1024,)
wq_b.weight (32768, 1024)    kv_norm.weight (512,)               wo_a.weight (8192, 4096)
wo_b.weight (4096, 8192)     o_gate.weight (8192, 1024)         vha.U/V (64, 16)
compressor.ape (128,512)     compressor.fused_wkv_wgate.weight (1024, 4096)
compressor.norm.weight (512,)
n_local_heads=64, head_dim=512, rope_head_dim=64（无 v_head_dim 属性）
```

## checkpoint → 模型名 的对应（这一层就是当年"没有来源"的三项）

| checkpoint | 模型参数 |
|---|---|
| `self_attn.linear_q_down_proj.weight` (1024,4096) | `fused_wqa_wkv.weight[0:1024]` |
| `self_attn.linear_kv_proj.weight` (512,4096) | `fused_wqa_wkv.weight[1024:1536]` |
| `self_attn.q_layernorm.weight` | `q_norm.weight` |
| `self_attn.kv_layernorm.weight` | `kv_norm.weight` |
| `self_attn.linear_q_up_proj.weight` (32768,1024) | `wq_b.weight` |
| `self_attn.linear_o_group_proj`（**无 `.weight` 后缀**）| `wo_a.weight` |
| `self_attn.o_proj.weight` (4096,8192) | `wo_b.weight` |
| `self_attn.gate_proj.weight` (8192,1024) | `o_gate.weight` |
| `self_attn.vha_postmix_U/V` | `vha.U/V` |
| `core_attention.attn_sink` (64,) | `attn_sink` |
| `core_attention.compressor.*` | `compressor.*` |

这张表解释了老审计里 `fused_wqa_wkv` / `wq_b` / `wo_a` "没有来源"的结论：
它们是**拼接/改名**后的目标名，用名字相等去比对自然找不到（严格加载的 NaN 毒化检查
在真机上给出 `uncovered=0`，说明插件 loader 实际完成了这些映射）。

注意 `linear_o_group_proj` 在 checkpoint 里**没有** `.weight` 后缀，一个按名字匹配的加载器会
漏掉它 —— 这是 M2 严格加载必须靠"参数侧 NaN 毒化"而不是"名字集合"的又一个实例。

## inverse RoPE：**只做一次**，位置在 fork 的 `_o_proj` 内（源码级结论）

- `DeepseekV4AmpereMLAAttention` 没有自己覆写 `_o_proj`，继承 `DeepseekV4ROCMAiterMLAAttention._o_proj`
  （`vllm/models/deepseek_v4/amd/rocm.py:1487`）；
- 该函数在 SM8x 上走 bf16 分支：`rocm_inv_rope_einsum(rotary_emb, o, positions, rope_head_dim, ...)`
  → wo_a → wo_b，即 **inverse RoPE 在 `_o_proj` 内做一次**；
- chip 里的注释也印证："The SM8x path runs o_proj through rocm_inv_rope_einsum and never calls this
  kernel (`fused_inv_rope_fp8_quant`)"，所以不存在第二个入口；
- 我们的 compat 覆写是
  `return super()._o_proj(self.vha(o), positions)` —— 只在**之前**插入 VHA，不引入任何旋转。

结论：**没有做两次**。VHA 只沿 head 轴混合、inverse RoPE 是对每个 head 用同一按位置的旋转，
两者线性可交换，所以"先 VHA 再交给父类 `_o_proj`"与插件原 Hopper 路径的顺序等价。
**经验性复核**（用 −1× 角度的逆旋转构造第二次应用、比较输出是否变成未旋转版本）留给 M3-e，
届时 8 层端到端的 logits 会直接暴露这个问题。

## 尚未完成

HCA 子模块的 fp32 数值对拍（`fused_wqa_wkv` / `q_norm` / `kv_norm` / `wq_b` / `wo_a` / `wo_b` /
`o_gate` / `vha`）需要按上表做显式映射后再比，正在写（`ernie_ref/hca_ref.py` 的初版用名字相等匹配，
matched=0，已定位原因就是上表）。
