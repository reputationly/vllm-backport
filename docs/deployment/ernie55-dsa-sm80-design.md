# ERNIE-5.5 在 A100（SM80）上的完整原生实现：设计、开发与验收规范

> 用途：给开发 Agent 的**开发 + 测试文档**；验收方按 §9 逐项核对，证据不全一律视为未通过。
> 目标：**一次交付**，43 层全部按 checkpoint 的原始结构运行，所有张量严格加载，跑在现网新基座上，
> 以 GPUStack 原生 mp 方式部署。不做降级版，不做过渡版。
>
> 前置阅读（按顺序）：
> 1. [`ernie55-port/dsa-audit-findings.md`](ernie55-port/dsa-audit-findings.md)：DSA 层权重未加载的审计证据
> 2. [`ernie55-newbase-port-design.md`](ernie55-newbase-port-design.md)：HCA 层迁到新基座的设计。
>    本文 §5.5 直接引用它的 §3、§4.2、§4.3。**它 §2 里"DSA 范围外"那一条由本文取代。**
>
> 以下结论都基于源码核对：fork 新基座 `0ba926a0`（`master-next`，现网镜像
> `arm64-sm80-dsv41-rc5-20261207-0ba926a0` 的源码）、老基座 `b5558c8f`，以及插件
> `vllm_ernie` 11-24 版（`ernie55-port/newbase/baseline/vllm_ernie_pkg.tgz`）。
> 开工前必须先在**镜像内**按 §6 M0 复核一遍。

---

## 1. 结论

| 问题 | 结论 |
|---|---|
| DSA 能不能在 A100 上原样实现？ | **能，而且大部分积木已经在 fork 里，并且已经在现网跑着。** ERNIE 的 DSA 层就是 DeepSeek-V3.2 / GLM-5 那种稀疏 MLA：latent 512 + rope 64 = 576 维，V 是 512 维，lightning indexer 有 64 个 head、head_dim 128、取 top-2048，K cache 用 FP8 ue8m0。现网 GLM-5.3 在 A100 上跑的正是这一套：`TRITON_MLA_SPARSE`（`vllm/v1/attention/backends/mla/triton_mla_sparse.py`）加上 indexer 的 Triton MQA logits 回退路径（`vllm/v1/attention/ops/mqa_logits_triton.py`，`sparse_attn_indexer.py` 里 `if not use_deep_gemm` 那一支）。 |
| 那当初为什么绕开了？ | 当时把 DSA 层往 **DeepSeek-V4** 的 Ampere 类（`TRITON_MLA_SPARSE_DSV4`，512 维、没有 kv_b）上套，结构对不上，最后直接换成了 HCA 类，结果就是审计里看到的权重没有来源、被截断、被丢弃。**正确的 SM80 目标后端是 V3.2 那条 `TRITON_MLA_SPARSE`，不是 V4 那条。** |
| 还缺什么 | 只缺两样**真正的代码**：① Triton 稀疏 MLA 内核加 **attention sink**（大约 40 行）；② 后端和 impl 把 sink 接进来，而且**少了 sink 必须报错**。现在的 XPU/Triton impl 会把 `sinks` 参数吞进 `**mla_args` 后**静默丢掉**（`xpu_mla_sparse.py` `XPUMLASparseImpl.__init__`），照着现状直接接，服务会起来，结果是错的。其余部分（SWA 合并、indexer 窗口裁剪、hadamard、VHA、门控）都在插件自己的 DSA 类里，是纯 Triton/torch，SM80 上能跑。 |
| 基座选哪个 | **只做新基座 `0ba926a0`。** 理由：① 插件原生 DSA 的 KV 页规格要用 `KVCacheSpec.block_stride_alignment`，这个字段只有新基座有（老基座 `kv_cache_interface.py` 里没有）；② 新基座是现网 DSV4.1 的基座；③ HCA 层反正要迁到新基座（第 7 条）。老镜像 `20261208b` 只用来做负对照（§7.4）。 |
| 最难的地方 | 不在内核，而在**"不报错但算错"**：sink 被丢、窗口内的 token 被 indexer 和 SWA 重复选中（重复计数）、权重静默截断、混合 KV 规划。所以验收以**独立参考实现逐层对拍 + 负对照**为主（§7）。 |
| 代码量 | fork 侧约 150 行（内核 + 后端 + 单测）；`ernie_compat` 侧约 300 行（DSA 绑定、严格加载、HCA 适配）；参考实现和捕获工具约 800–1000 行（只用于测试，不进镜像）。**主要成本在验证**：逐层对拍要拉起一次单节点切片模型和若干次 4 节点整模型。 |

---

## 2. 现状（为什么现在的 A100 版不可信）

详见 `dsa-audit-findings.md`，这里只列和设计有关的几条：

- `rc5_compat._patch_dsa_to_ampere` 把 `M.Ernie5_5DSAAttention` 换成了 HCA 的 Ampere 类，所以第 7/14/21/28/35/42 层的情况是：`fused_wqa_wkv`、`wq_b`、`wo_a` 没有权重来源；`wo_b`、`o_gate` 只装进了一半；`q_a_proj`、`q_b_proj`、`kv_a_proj_with_mqa`、`kv_b_proj` 和 5 个 `indexer.*` 被 `patch_loader` 跳过。
- `rc5_compat._patch_dsa_backend` 把 DSA 后端指到了 `DeepseekV4AmpereMLASparseBackend`，同时用 `validate_configuration → []`、`_check_sink_backend → None` **关掉了所有校验**。
- `patch_loader` 把"名字对不上就跳过"做成了默认行为，加上 experts_int8 下不做严格加载检查，这类错误在启动时完全看不到。
- HCA 层的 compressor 和 VHA/门控从来没有和独立参考实现对过拍（之前的逐层对拍是 5/6，缺的正是 compressor 和 indexer）。

**设计原则由此而来**：删掉所有"关校验""跳过"的补丁；每一处 ERNIE 特有的语义都要和独立参考实现对拍，并用负对照证明这次对拍有区分力。

---

## 3. 目标形态

| 层 | 数量 | 结构（= checkpoint） | SM80 实现 |
|---|---|---|---|
| HCA（ratio 128） | 37 | DSV4 结构：`linear_q_down_proj`/`linear_kv_proj`/`linear_q_up_proj`/`linear_o_group_proj`/`o_proj`/`gate_proj`/VHA/sink | 插件 HCA mixin + `DeepseekV4AmpereMLAAttention`（新基座）；适配方式见 `ernie55-newbase-port-design.md` §4.2 |
| DSA（ratio ≤ 0） | 6 | 插件原生 `Ernie5_5DSAAttention`：MLA（`q_a_proj`/`q_b_proj`/`kv_a_proj_with_mqa`/`kv_b_proj`）+ `Ernie5_5Indexer` + SWA 128 + sink + VHA + `gate_proj`→`o_gate` + `o_proj`→`wo_b` | 插件类**原样**；只把它的注意力后端从 `FLASHMLA_SPARSE` 换成 sink-capable 的 `TRITON_MLA_SPARSE` 子类（§5.1、§5.2） |
| DSpark 草稿层 | 3 | HCA（`to_bundled_dspark_draft`：草稿层都是 HCA） | 同 HCA |

DSA 层的数据流，全部来自插件 `nvidia/attention.py` `Ernie5_5DSAAttention.forward`，**不改**：

```
h ─ fused_qkv_a_proj ─┬─ q_c ─ q_a_layernorm ─┬─ o_gate ──────────────────────────────┐
                      │                       ├─ q_b_proj → q[nope 192 | rope 64] (RoPE, 非 neox, rope_theta)
                      │                       └─ indexer(h, q_c, pos) → top-2048（只在 [0, pos+1-128) 里选）
                      └─ kv_c ─ kv_a_layernorm ; k_pe (RoPE)        │
merge_swa_topk: 每行 = [topk[:n] | pos-127 … pos | -1 …]，宽 2176 ──┘
sparse MLA(MQA 吸收形式, 576/512, scale = 256^-0.5, sink) → W_UV → o[64 头 × 256]
o → VHA(头间混合) → × sigmoid(o_gate) → wo_b
```

KV cache（每个 DSA 层、每个 token）：

| cache | 格式 | 字节 | 和官方 H100 路径相比 |
|---|---|---|---|
| MLA latent | **bf16**，576 维 | 1152 | 精度 ≥ 官方（官方 fp8_ds_mla 的 nope 部分是 fp8） |
| indexer K | FP8 e4m3 + ue8m0 scale（V3.2 布局） | 132 | **相同**（`dsa_indexer_uses_fp4` 在非 Blackwell 上恒为 FP8） |

> DSA latent 固定用 bf16，不跟 `--kv-cache-dtype fp8` 走。原因：`TRITON_MLA_SPARSE` 的 fp8 是 per-tensor 单一 scale（`_k_scale_float`，默认 1.0），rope 部分也会被量化，比官方 fp8_ds_mla 更粗。这只涉及 6 层，代价是每 1M token 每张卡约 1.2–2.3 GiB（看这个 PP stage 上有几个 DSA 层）。如果 M0-4 证明新基座的 KV 规划不支持组间 dtype 不同，**停下来报告**，不要自己改成 fp8。

---

## 4. 代码位置与分工

| 位置 | 改什么 | 为什么放这里 |
|---|---|---|
| fork 分支 `ernie55-dsa-sm80`（从 `master-next@0ba926a0` 切出） | `vllm/v1/attention/ops/triton_mla_sparse_kernel.py`（sink）、`vllm/v1/attention/backends/mla/triton_mla_sparse.py`（sink 透传）、`tests/kernels/attention/test_triton_mla_sparse_kernel.py`（单测） | sink 是通用能力，参数可选、默认行为不变，GLM-5.3 不受影响；纯 Python/Triton，不需要重新编译 |
| `docs/deployment/ernie55-port/newbase/ernie_compat/` | DSA 绑定（§5.2）、严格加载（§5.4）、HCA 适配（§5.5）、捕获钩子（§7.2） | 插件源码保持原样，所有适配都在 compat 层，可以审计 |
| `docs/deployment/ernie55-port/newbase/patches/` | 删掉 `_patch_dsa_backend`、`_patch_dsa_to_ampere`、`patch_mapper` 里的 DSA 别名；`patch_loader` 换成 §5.4 | 见 §5.6 |
| `docs/deployment/ernie55-port/newbase/ernie_ref/` | 纯 torch 参考实现与对拍脚本（§7） | 只用于测试，**不进镜像** |
| 镜像 | `FROM` rc5 镜像的**完整 digest**；覆盖 §4 第一行列出的 2 个 vllm 文件；装 compat payload | 覆盖的 vllm 文件**只允许**这 2 个，加上 `ernie55-newbase-port-design.md` §4.5 已列的 `ernie55_bridge.py`、registry 一行、`mtp_validation.py` |

镜像名：`swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-ernie55-native-<YYYYMMDD>-<shortsha>`。

---

## 5. 设计

### 5.1 Triton 稀疏 MLA 内核加 sink（fork）

**语义**（和 FlashMLA `attn_sink`、ROCm `ROCMAiterMLASparseImpl` 的 sink 后处理一致；sink 是自然对数单位，**不乘** softmax scale）：

```
s_i = sm_scale · q·k_i      （i 取遍有效 index）
out = Σ exp(s_i) · v_i / ( Σ exp(s_i) + exp(sink[h]) )
没有有效 index 的行 → out = 0（只有 sink 的质量），不能出现 NaN
```

**接口**：

```python
def triton_mla_sparse_attention(
    q, kv, indices, sm_scale, num_kv_splits=None, sm_count=None,
    k_scale=1.0, sinks: torch.Tensor | None = None,   # 新增：[num_heads_q] fp32, contiguous
) -> torch.Tensor
```

**实现要点**：
- 新增 constexpr `HAS_SINK`，`sinks is None` 时编译期剪掉，**不传 sink 时生成的代码和现在完全一样**（GLM-5.3 零影响）。
- `_sparse_mla_kernel_final`：`e_max` 是 log2 域（`qk` 已经乘过 `sm_scale·LOG2E`）。
  **"有没有有效 key"不能用 `e_sum > 0` 判断**：全被掩码的 tile 里 `qk ≡ NEG_LARGE`（`triton_mla_sparse_kernel.py:109/154`），
  `qk − n_e_max = 0`，`p = exp2(0) = 1`，所以 final 路径空行的 `e_sum` 等于**被掩码位置的个数**而不是 0
  （`e_sum_safe` 在这条路径上其实是死代码；现状"空行输出 0"是靠 `v` 被掩码成 0 偶然成立的）。
  正确判据是 `e_max > NEG_LARGE/2`，且不要依赖 `exp2(+1e30) = inf` 的巧合。
  写法：`m = max(e_max, sink·LOG2E)`；`denom = e_sum·exp2(e_max − m) + exp2(sink·LOG2E − m)`；
  `out = where(has_valid, acc·exp2(e_max − m) / denom, 0)`，`has_valid = e_max > NEG_LARGE/2`。
- split 路径：stage-1 不动（它写出 `mid_lse = (e_max + log2(e_sum))·LOGE2`，已是自然域）。
  `_sparse_mla_merge_kernel` 合并完各 split 以后把分母改为 `e_sum + exp(sink − e_max)`，
  `has_valid` 用 `tlogic > −1e30/2`（merge 的 `e_max` 初值是 −1e30）。
  **两条路径空行语义不同**：final 空行 `e_sum = 掩码个数 > 0`；split→merge 空行 `e_sum = 0`
  （`exp(tlogic + 1e30) = 0`）。U1 必须分别覆盖。
- sink 按**本 rank 的本地 head** 索引（`cur_head`），TP 切分由调用方保证（`attn_sink` 参数本身就是 `[num_local_heads]`）。
- 断言：`sinks.dtype == float32`，`sinks.numel() == num_heads_q`，`sinks.is_contiguous()`。
- `_warmup_autotune`（`triton_mla_sparse.py:87-105`）预热时必须**带 sinks**：带 sink 是另一个编译变体，
  不预热会让第一个真实请求触发编译，E8 的首请求数据失真。
- 备选实现（仅当内核改动出问题时启用，不作首选）：让内核额外返回 `lse`，在 torch 侧按 ROCm 的
  `logaddexp` 做 post-scale（`rocm_aiter_mla_sparse.py:1436-1455`）。代价是 final 路径要多一个输出，
  空行仍要 `has_valid`；split 路径反而更简单。

**单测**（扩展现有的 `tests/kernels/attention/test_triton_mla_sparse_kernel.py`，参考实现用同目录里已有的 torch 稀疏参考，或 `rocm_aiter_mla_sparse.reference_mla_sparse_prefill` 再加上 sink 后处理）：

| 用例 | 断言 |
|---|---|
| heads ∈ {16, 64}，topk ∈ {2048, 2176}，splits ∈ {1, 2, 4, 8, 16}，tokens ∈ {1, 7, 513} | 和 fp32 参考比：max abs ≤ 2e-2，mean abs ≤ 2e-3 |
| `sinks = -inf` | 和不传 sink 的输出**逐位相同** |
| **整行全是 -1 + 有限 sink**（final 路径） | 输出 = 0，无 NaN/Inf；注意此路径空行 `e_sum = 掩码个数 > 0` |
| **整行全是 -1 + 有限 sink**（split 路径，splits ∈ {2,4,8}） | 输出 = 0，无 NaN/Inf；此路径空行 `e_sum = 0` |
| 某些行全部是 -1 | 输出 = 0，没有 NaN/Inf |
| sink 很大（+20） | 输出 → 0，单调 |
| 重复 index（构造） | 和参考一致（内核本身不去重，去重由 §5.3 在上游保证） |
| split 与 final 两条路 | 结果一致到 ≤ 1e-3 |

### 5.2 DSA 层绑定（`ernie_compat`，不改插件源码）

```python
class Ernie5_5TritonMLASparseImpl(TritonMLASparseImpl):
    def __init__(self, *args, sinks: torch.Tensor | None = None, **kwargs):
        if sinks is None:
            raise RuntimeError("ERNIE DSA requires attention sinks")
        super().__init__(*args, **kwargs)
        self.sinks = sinks          # 就是模块上的 attn_sink Parameter，权重加载后自动跟着变
    def _forward_bf16_kv(self, q, kv, topk_indices, attn_metadata):
        # 和基类相同，只多传 sinks=self.sinks
        ...

class Ernie5_5TritonMLASparseBackend(TritonMLASparseBackend):
    get_impl_cls = staticmethod(lambda: Ernie5_5TritonMLASparseImpl)
    supports_sink = classmethod(lambda cls: True)
```

要绑定和替换的东西：

| 插件符号 | 处置 |
|---|---|
| `A.Ernie5_5FlashMLASparseBackend` | 替换为 `Ernie5_5TritonMLASparseBackend`（插件在 `Ernie5_5DSAAttention.__init__` 里按模块属性读取，替换后生效；M0-2 要确认它确实是运行时按名字读取，而不是 import 时就绑死了） |
| `A._check_sink_backend` | 替换为"放行 + 构造后断言"，**不要**在函数里解析 skip 列表去猜有效 dtype。断言（任一不符即 `raise`）：① `type(mla_attn.attn_backend) is Ernie5_5TritonMLASparseBackend`；② `type(impl) is Ernie5_5TritonMLASparseImpl`；③ `mla_attn.kv_cache_dtype == "auto"`（DSA latent 实际是 bf16）；④ `impl.sinks is <本层 attn_sink 参数>`；⑤ 本层 `indexer` 的 KV spec dtype 仍是 fp8/uint8 布局（`sparse_attn_indexer.py:568-574`），确认 skip-layers 没有波及 indexer。**禁止**换成 `lambda: None` |
| `M.Ernie5_5DSAAttention` | **保持插件原类**（删掉 `_patch_dsa_to_ampere`） |
| DSA latent dtype | **首选** `--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7,14,21,28,35,42`（`mla_attention.py:520-528` 按层号把命中的层改成 `auto`，DSA 的 prefix `model.layers.7.attn.attn` 能解析出 7）。**备选**：包一层 `Ernie5_5MLAAttention.__init__`（`attention.py:869` 传进去的就是那个 `copy.copy` 副本，包它不会触发 Phase 3）。⚠️ **不要**包外层 `Ernie5_5DSAAttention.__init__`：副本在它内部产生，外层拿不到；也不要临时改共享的 `vllm_config.cache_config`，会污染随后构建的 HCA 层 |
| `sparse_mla_force_mqa = True` | 插件自己会设，保留：prefill 也必须走 MQA 吸收形式，因为稠密 prefill 后端加不了 sink |

**启动时必须打印**（每个 DSA 层打一行，验收逐行核对）：

```
[ernie-dsa] layer=7 backend=Ernie5_5TritonMLASparseBackend impl=Ernie5_5TritonMLASparseImpl
            head=576 v=512 local_heads=16 sinks=16 latent_dtype=bfloat16 indexer=FP8 topk=2048 window=128 width=2176
```

**已在真机验证的三条新基座事实（2026-12-08，见 `ernie55-port/newbase/evidence/`）**

1. **per-layer KV hook 已改名**：`get_kv_cache_spec()` 在新基座不存在，改为
   `get_kv_cache_config() -> KVCacheLayerConfig`（frozen）。插件的两处覆盖（`Ernie5_5MLAAttention`、
   `Ernie5_5IndexerCache`）在新基座上是死代码，`_dsa_page_spec` 必须由 compat 重挂。
2. **`MLAAttention.__init__` 会重建 impl**，重建出来的实例拿不到 `sinks` →
   `impl.sinks is None`，**ERNIE 的 attention sink 会静默失效**。compat 必须在层构造末尾
   重新注入 `impl.sinks = self.attn_sink` 并把"sinks 非空"作为断言。
3. **mHC 入口直接用 fork 的实现**：插件自带的是 20261202 之前的副本，多传
   `use_tilelang_fallback`，且 broadcast 变体把 `hc_mult` 传成 4（fork 传 `hc_mult=1`），
   触发 `assert x.shape[1] == hc_mult * hidden_size`。

**两条路线与 KV 规划的交互（M0-4 的核心）**

`--kv-cache-dtype-skip-layers` 会触发 `platforms/interface.py:821-825` 的 **Phase 3**
(`_align_heterogeneous_kv_block_size`)，它：
- 传的是 `backend_classes[0]`（第 0 层 = HCA 的后端）；
- 用 `model_config.get_head_size()` / `get_num_kv_heads()` 对**整模型**估一份 per-token page
  （`interface.py:893-897`），而 ERNIE 的 HCA 与 DSA 行宽本来就不同，这个单一估算必然只对一组成立；
- 注释明写 "**May override the user's --block-size**"，并带
  `assert largest_padded_page >= primary_page`（`:921`）。

而且 `skip_page_size_padded` 这个"自动补齐"hint **只被普通 `Attention` 的 sliding-window 分支读取**
（`attention.py:689`），`mla_attention.py` 里 0 处引用 —— 也就是说 **MLA 层（= 我们的 6 个 DSA 层）不吃它**，
DSA 的 page 仍然只由插件的 `_dsa_page_spec`（block 64 + `block_stride_alignment`）决定。

因此 M0-4 必须两条路线都测：先测 skip-layers（条件是 Phase 3 没抬高 `block_size`），
不成立再测 `Ernie5_5MLAAttention.__init__` 包装（完全不触发 Phase 3）。

### 5.3 Indexer 在 SM80 上的契约（预期不需要写代码，但必须逐条验证）

插件 `Ernie5_5Indexer` + `Ernie5_5IndexerMetadataBuilder` 在 SM80 上依赖的东西：

| 依赖 | 新基座情况 | 验证（§7.1 U2–U5） |
|---|---|---|
| `ops.hadacore_transform`（q/k 每行做 Hadamard） | CMake `HADACORE_ARCHS "8.0+PTX;9.0+PTX"`，SM80 已编译 | 和 `scipy.linalg.hadamard(128)/√128` 比，128 维、行数不是 4 的倍数（插件有 tail pad） |
| `per_token_group_quant_fp8(..., use_ue8m0=True)` | 优先走 CUDA `per_token_group_fp8_quant`，不走 Triton fp8 | 和 torch 模拟的 ue8m0 量化逐位比 |
| prefill logits | `fp8_mqa_logits_triton(..., cu_seqlen_ks, cu_seqlen_ke)`：**读的是 builder 改过的 `cu_seqlen_ke`**，窗口裁剪生效 | U4 |
| decode logits | `fp8_paged_mqa_logits_triton` 读 `decode.seq_lens`：**读的是 builder 改过的 windowed seq_lens** | U4，含 `decode_lens > 1`（DSpark 校验行） |
| `get_paged_mqa_logits_metadata` | 有 `has_deep_gemm()` 保护，SM80 不调用 | — |
| FP4 indexer cache | 非 Blackwell 上 `dsa_indexer_uses_fp4` 恒为 False | 启动日志 `Using FP8 indexer cache` |
| top-k 输出是请求内的局部下标 | `merge_swa_topk` 依赖这一点 | U5 |

**这一节的关键不变量**（违反了就是静默错误，必须有自动检查）：
1. 合并后每一行：indexer 段的所有下标 `< pos + 1 − 128`；窗口段是 `[max(0, pos−127), pos]`；**没有重复下标**。如果 indexer 没被裁掉窗口，窗口里的 token 会被计两次，softmax 被扭曲，但不会报错。
2. `pos + 1 ≤ 128` 时 indexer 段为空，整行只有窗口。
3. 有效下标都 `≤ pos`（因果）。

实现一个调试开关 `ERNIE_DSA_CHECK=1`：每次 DSA forward 之后在 GPU 上检查 1–3（用一个小 Triton 核或者 torch 向量化实现），违反时 `raise`。对拍和浸泡测试时打开，生产关闭。

### 5.4 严格加载（替换 `patch_loader`）

一律 fail-closed，BF16 和 experts_int8 **同一套规则**：

1. **每一个 checkpoint 张量都必须被消费。** 显式 allowlist 默认为空；需要加任何条目都必须在 REPORT 里写明理由（例如关闭 DSpark 时的 `model.mtp.*`）。未消费的张量 → 启动失败，并打印前 50 个名字。
2. **每一个参数都必须被写入。** 用 `weight_loader` 包装记录 `(param_name, shard_id)`；merged 参数的每个 shard 都要到齐；VHA 的派生 buffer `m` 和 `fold_vha` 不在检查范围内。
3. **整体形状校验。** 写入之前先按参数类型推算 checkpoint 张量应有的完整形状：Column 类是 `output_dim` 乘 tp，Row 类是 `input_dim` 乘 tp，Replicated 完全相等，merged 类按 `output_sizes[shard_id]` 算；`attn_sink` / VHA `U,V` 按本地 head 切片。**对不上就 raise**。这是审计里"静默截断一半"的直接防线。
4. **切片哈希**（`ERNIE_LOAD_AUDIT=<dir>`）：对第 6、7、14、21、28、35、42 层以及 1 个 MoE 层，每个 rank 把参数的 sha256 写成 json；`ernie_ref/check_load_slices.py` 从 safetensors 独立算出这个 rank 应得的切片并逐位比对。experts_int8 的专家权重比的是**反量化前**的源切片，所以对专家只校验 1–3，不做哈希。

启动日志（**按层打印**，不只给全局汇总）：

```
[ernie-load] layer=6 consumed=16 params=16 unloaded=0 shape_mismatch=0
[ernie-load] layer=7 consumed=16 params=16 unloaded=0 shape_mismatch=0
...
[ernie-load] total consumed=<N> params=<M> unconsumed=0 unloaded=0 shape_mismatch=0
```

期望值由 `ernie_ref/expected_counts.py` 从 checkpoint 的 `model.safetensors.index.json`
**独立算出**（按层统计张量数），不能拿 `dsa-audit-findings.md` 里那张"坏掉时的映射表"当期望
—— 那张表是故障样本，只用于说明现状为什么错。

### 5.5 HCA 层（新基座迁移）

完全按 `ernie55-newbase-port-design.md` §3（D1–D14）和 §4.2 实现，有以下修正：
- §4.2 示例里的 `Ernie5_5DSA_Ampere` 类**整个删掉**，DSA 走 §5.2。
- §4.3 门控表的修正：`patch_mapper`（DSA norm 别名）由 applied 改为**删除**；`patch_loader` 由 applied 改为**被 §5.4 取代**；HCA/DSA Ampere 适配改为"只改 HCA"。
- 双重 inverse RoPE、mixin 的 `forward` 盖掉 `AmpBase.forward`、`patch_parser`、`_patch_shared_head`、HCA 的 RoPE 选择（D7）这几个风险全部照原文处理，并纳入 §7 的逐层对拍。

### 5.6 补丁清单的最终状态

| 补丁 | 新状态 |
|---|---|
| `_patch_dsa_backend`、`_patch_dsa_to_ampere`、`patch_mapper` 的 DSA 别名、`patch_loader` 的跳过逻辑 | **删除**（源码里不能再出现） |
| 其它补丁 | 按 `ernie55-newbase-port-design.md` §4.3 门控 |
| 任何 `except Exception: return` | 在 SM8x 上禁止；只有特征检测判定"不需要"时才允许 skipped，并且要打印原因 |

### 5.7 KV 规划、CUDA graph、PP、DSpark、mp

- **KV 规划**：DSA 的 latent 和 indexer 规格用插件原生的 `_dsa_page_spec`（manager block 64，`block_stride_alignment = lcm(512, hca_row, dsa_row)`）。插件里算 `hca_row` 用的是 Hopper 上 FlashInfer HCA 的 bf16 行（`head_dim·2`），而 A100 上的 HCA 是 Ampere fp8 布局，**这个对齐值在 A100 上是否合适必须在 M0-4 用切片模型实测**：打印每组的 page size、stride 和最终 KV token 数。不合适就停下来报告，不许用 `VLLM_KV_CACHE_LAYOUT` 等环境变量碰运气绕过。
- **CUDA graph**：生产用 `FULL_DECODE_ONLY` 且 `VLLM_USE_BREAKABLE_CUDAGRAPH=0`。这种情况下插件 `_indexer_and_attn` 上的 `@eager_break_during_capture` 不起作用，indexer 和 sparse MLA 会被**整段捕获进 graph**。`TritonMLASparseMetadataBuilder` 声明的是 `UNIFORM_BATCH`；`Ernie5_5IndexerMetadataBuilder` 用的是持久 buffer（`windowed_seq_lens_buffer`）。graph 和 eager 的一致性由 §7.3 E5 验证。
- **PP + DSpark**：草稿层都是 HCA，不涉及 DSA。`patch_aux_pp` 保持原样。DSpark 校验时一行有多个 token（`decode_lens > 1`），U4 和 E6 必须覆盖。
- **mp / GPUStack**：4 台都用 `vllm serve`；head 不加 `--headless`，follower 加 `--headless`；`--nnodes 4 --node-rank 0..3`，`--master-addr`/`--master-port` 四台一致；每台都设 `VLLM_HOST_IP`；`backend_parameters` 里**显式写** `--distributed-executor-backend mp`（GPUStack 的 `should_default_to_ray` 在没写的时候可能默认走 ray）。禁止用 `python3 -m vllm.entrypoints.openai.api_server`，这个入口不认 `--headless`。

---

## 6. 开发步骤（每一步有门槛，不过门槛不进下一步）

### M0 先核对事实（镜像内，开工前）

| # | 核对内容 | 期望 | 不符合时 |
|---|---|---|---|
| M0-1 | `ls <ckpt>/*.py`；`config.json` 里的 `hybrid_mla_*`、`index_*`、`sliding_window`、`compress_ratios`、`rope_scaling` | 记录原文；如果 checkpoint 自带官方 modeling 代码，§7 的参考实现**以它为准**，插件代码作为第二参照 | 报告 |
| M0-2 | 插件 `Ernie5_5DSAAttention.__init__` 是否运行时按模块属性读 `Ernie5_5FlashMLASparseBackend` 和 `_check_sink_backend` | **已核实：是**（`attention.py:869` 在 `__init__` 内用模块全局；`:842` 调模块函数 `_check_sink_backend`）。compat 直接替换模块属性即可，不需要包装 `__init__` | — |
| M0-3 | 新基座 `MLAAttention(..., sinks=...)` 是不是走 `extra_impl_args` 到达 impl | 是（`mla_attention.py` 491/637 行附近） | 报告 |
| M0-4 | ✅ **已通过**（`evidence/M0-4-runtime.md`）：8 层切片单节点 TP4 起服务，HCA fp8_ds_mla 与 DSA bf16 共存，KV 37,308 tokens；2 节点 TP4×PP2（`evidence/M0-6-mp2node.md`）KV 162,629。以下为原始要求：切片模型（§7.2：前 8 层，含 DSA 第 7 层，真实权重，TP4 单节点）**两条路线都测**：① skip-layers；② 包 `Ernie5_5MLAAttention.__init__`。每次记录下面 5 条 | ①②任一路线满足全部 5 条即可进入 M1 | **停**，报告日志与两条路线的差异 |
| M0-5 | `git diff 0ba926a0 <镜像内 vllm>`，只看 §4 列出的文件 | 一致 | 报告 |

**M0-4 的五条断言**（每次启动都要打印并存证，缺一条视为未通过）：

| # | 断言 | 期望 |
|---|---|---|
| a | Phase 3 是否触发 | 打印 `skip_page_size_padded` 是否非空、日志里有没有 `Setting attention block size to` |
| b | `cache_config.block_size` | before → after **都是 256**（被抬高即视为该路线不满足） |
| c | `_check_aligned_block_size` | 不抛错 |
| d | 6 个 DSA 层的 spec | `block_size` / `page_size` / `block_stride_alignment` 的实际值，且与 HCA 组能共存 |
| e | 1M 上下文下的 KV token 数 | 记录数值，和现网 INT8 的 2,389,241 对比（供 M4 判断容量是否够） |

### M0-6 2 节点 mp 冒烟（必须用 `vllm serve`）

用 8 层切片模型 + `TP4×PP2`，**入口必须是 `vllm serve`**（`run_headless` 只存在于
`vllm/entrypoints/cli/serve.py:151/182`；新老基座的 `openai/api_server.py` 里 `headless` 出现次数都是 0，
我们之前那次 `collective_rpc should not be called on follower node` 就是用了 api_server 入口、
`--headless` 被 argparse 收下但无人消费导致的）。

判据：head 端出现 `Application startup complete`，follower 日志里出现 `headless multiproc executor`，
`/v1/chat/completions` 正常返回。

### M1 内核 sink（fork 分支）
§5.1 实现 + 单测。门槛：§7.1 U1 全过；不传 sink 时 GLM-5.3 现有单测和 `test_triton_mla_sparse_nope.py` 全过。

### M2 compat：DSA 绑定 + 严格加载 + HCA 适配
§5.2、§5.4、§5.5、§5.6。门槛：切片模型启动，`[ernie-dsa]` 和 `[ernie-load]` 两行都符合期望，`ERNIE_LOAD_AUDIT` 切片哈希全部一致。

### M3 参考实现与逐层对拍（切片模型）
§7.2。门槛：L1–L4 达标，**并且** N1–N4 负对照全部按预期失败。

### M4 整模型 4 节点（生产配置）
TP4×PP4，experts_int8，`--block-size 256`，`--kv-cache-dtype fp8`（HCA），DSpark(3)，`FULL_DECODE_ONLY`，`--max-model-len 1048576`，mp 方式启动。门槛：§7.3 E1–E7。

### M5 GPUStack 原生部署 + 浸泡
按 §5.7 的方式在 GPUStack 注册；2 小时浸泡。门槛：§7.3 E8–E9。

---

## 7. 测试要求

### 7.1 单元测试（单卡，fork 的 pytest 或 `ernie_ref/tests/`）

| # | 内容 | 门槛 |
|---|---|---|
| U1 | §5.1 内核 sink 全部用例 | 见 §5.1 表 |
| U2 | `hadamard_rows` 对照显式 Hadamard 矩阵，行数 ∈ {1, 3, 4, 1000} | max abs ≤ 1e-2（bf16） |
| U3 | indexer Q 的 ue8m0 FP8 量化和 torch 模拟（`torch.float8_e4m3fn` 存储 + 2 的幂 scale）对比 | 逐位一致 |
| U4 | 用真实的 `Ernie5_5IndexerMetadataBuilder` 构造 prefill 分块、纯 decode、`decode_lens=4`（DSpark 校验）三种 batch，跑 `SparseAttnIndexer` 的 Triton 路径，检查 §5.3 的不变量 1–3 | 0 违反 |
| U5 | `merge_swa_topk`：pos ∈ {0, 1, 127, 128, 129, 2175, 2176, 100000} | 和 §5.3 定义逐元素一致 |

### 7.2 逐层对拍（核心证据）

**参考实现 `ernie_ref/`**（纯 torch，fp32 计算，**不 import vllm**，权重直接从 safetensors 读取，**不经过 vLLM 的加载器**，所以它同时也在检验加载是否正确）：

- `ref_dsa.py`：按 §3 的数据流写 DSA 层。indexer 打分用 fp32，**另外**提供一个"FP8 模拟"模式：K/Q 按 ue8m0 FP8 量化后再打分，用来和 A100 的 top-k 比集合。top-k 用 `torch.topk`，下标只在 `[0, pos+1−128)` 里取；sparse 注意力带 sink；W_UK/W_UV 用 `kv_b_proj` 显式展开（**不吸收**，这样和 vLLM 的吸收形式是两种独立写法）。
- `ref_hca.py`：按插件 HCA mixin 加 DSV4 语义写 HCA 层（SWA 128 + C128 compressor + sink + inverse RoPE + grouped `wo_a` + 门控 + VHA）。compressor 和稀疏注意力的语义**以 `vllm/models/deepseek_v4/cpu/`（cpu_compressor.py、cpu_sparse.py、cpu_mla.py）为第二参照**，这是一条和 Ampere Triton 路径完全独立的纯 torch 实现。
- 参考实现只按插件 / checkpoint 自带 modeling 代码 / DSV4 CPU 实现写，**不许照抄 Ampere 或 Triton 路径的代码**，否则对拍就失去了独立性。

**捕获**（`ERNIE_CAPTURE=<layers>:<dir>`，compat 里给 `model.layers[i].attn` 加 forward hook）：每一步记录 `positions`、输入 `hidden_states`、输出，按 PP rank 和 TP rank 0 落盘。单个请求，prefill 分块和 decode 步都要拼回完整序列。

**切片模型**：`--hf-overrides` 设 `num_hidden_layers=8`，`compress_ratios` 取前 8 个值，**vocab 和 tokenizer 保持原样**（不要重蹈 `vocab_size=4096` 触发 CUDA index 断言的覆辙），真实 BF16 权重，TP4 单节点，DSpark 关闭。

**输入**：中英文混合长文，长度 3K、32K、128K，每个都做 prefill + 64 步 greedy decode。128K 那组只在 2048 个采样位置上算参考（包括最后 512 个位置和全部 decode 位置）。

| # | 指标（逐 token，按 vLLM 输出 vs 参考） | 门槛 |
|---|---|---|
| L1 | DSA 层（第 7 层）输出：余弦相似度 | 均值 ≥ 0.999，p1 ≥ 0.995 |
| L2 | DSA 层输出：相对 Frobenius 误差 | ≤ 3e-2 |
| L3 | DSA top-k 集合 vs FP8 模拟参考：Jaccard | 均值 ≥ 0.98，p1 ≥ 0.90（差异只允许出现在分数并列 / 接近的位置，必须附分数分布） |
| L4 | HCA 层（第 0–6 层中至少 3 层，必须含第 6 层）：同 L1/L2 | 同 L1/L2 |
| L5 | `ERNIE_DSA_CHECK=1` 全程 | 0 违反 |

**负对照（必须失败；只要有一个没失败，就说明对拍手段没有区分力，L1–L4 作废，需要先收紧指标）**：

| # | 怎么制造 | 必须被哪项拦下 |
|---|---|---|
| N1 | 老镜像 `20261208b`（现网这套）第 7 层 | L1 远低于门槛 |
| N2 | 在 impl 里把 sink 去掉（传 `-inf`） | L1/L2 失败；如果按整体平均失败不了，就改用**逐 head** 的最大相对误差作为门槛，并把这条写进 REPORT |
| N3 | builder 不做窗口裁剪（让窗口 token 重复计数） | L5 和 L1/L2 失败 |
| N4 | indexer 换成随机 top-k | L3 和 L1 失败 |
| N5 | HCA 双重 inverse RoPE（沿用 `ernie55-newbase-port-design.md` 的 negctrl） | L4 失败 |

### 7.3 整模型（4 节点，生产配置，mp）

| # | 内容 | 门槛 |
|---|---|---|
| E1 | 启动日志：6 行 `[ernie-dsa]`、`[ernie-load] … unconsumed=0 unloaded=0 shape_mismatch=0`、`Using FP8 indexer cache`、shim 状态表 | 全部符合期望 |
| E2 | 每个 PP stage 至少抽 1 个 DSA 层，在整模型上重复 L1/L2（32K 输入） | 同 L1/L2 |
| E3 | 长上下文检索：单 needle / 多 key / 多 value，各长度 50 题，长度 8K、32K、128K、512K | 每个长度准确率 ≥ 95%。同一时间窗口里用老镜像跑同一套题，**两组数字都要写进报告** |
| E4 | 长文 PPL：≥ 32K 的文档 20 篇，只统计后半段 token | 报告新、老镜像的数值；新镜像必须更低 |
| E5 | CUDA graph 与 eager：10 个 prompt，greedy 生成 128 token | token 完全一致；不一致时逐位置 logprob 差 ≤ 1e-2，且只出现在并列位置 |
| E6 | DSpark 开、关：同上 10 个 prompt，greedy | 输出完全一致；报告接受率 |
| E7 | 22 题集 + 扩展题集（≥ 300 题，含 ≥ 50 道长上下文问答），各跑 2 遍测出噪声底 | 不低于老镜像减去噪声底；长上下文那部分必须高于老镜像 |
| E8 | 性能：c=1 和 c=8，输入/输出 2K/256、32K/256、128K/64 | 报告 TTFT/TPOT/吞吐和老镜像对比；**32K c=1 的 TTFT ≤ 老镜像 × 1.25**（A100 上 prefill 是 Triton 路径的主要风险）；32K c=1 的 TPOT ≤ 老镜像 × 1.25；KV 容量在 1M 上下文下并发 ≥ 1.0 |
| E9 | GPUStack 原生 mp 部署后浸泡 2 小时（混合长度，c=8） | 0 NaN、0 重启、0 `ERNIE_DSA_CHECK` 违反（浸泡期间开启） |

### 7.4 测试纪律
- 参照组（老镜像）必须和候选组**在同一时间窗口内**重测，不许拿历史数字顶替。
- 每次启动前确认 4 台的 `nvidia-smi` 都接近 0 MiB，并把这次检查写进证据。
- 每一项都要存原始数据（json 和关键日志段）到 `newbase/evidence/`，REPORT 里只放结论和路径。

---

## 8. 交付物

- fork 分支 `ernie55-dsa-sm80`：内核 sink + 后端 + 单测，附 pytest 汇总行。
- `docs/deployment/ernie55-port/newbase/`：`ernie_compat/`、`patches/`、`ernie_ref/`、`install.sh`、`build_image.sh`、`evidence/`、`REPORT.md`（按 §9 的表逐项填写）。
- 镜像 tag 和 digest；GPUStack 模型配置（`backend_parameters` 和环境变量的原文）。

---

## 9. 验收标准（验收方逐项核对；任何一项缺证据都算不通过）

| # | 项 | 证据 |
|---|---|---|
| A1 | §5.6 删除清单在源码里确实不存在 | `grep` 输出 |
| A2 | U1–U5 全过 | pytest 汇总行 |
| A3 | 切片哈希全部一致（7 个注意力层 + 1 个 MoE 层，所有 rank） | `check_load_slices.py` 输出 |
| A4 | L1–L5 达标 | 对拍 json + 分布图 |
| A5 | N1–N5 全部按预期失败 | 对拍 json |
| A6 | E1 启动日志逐行符合 | 日志段 |
| A7 | E2 达标 | json |
| A8 | E3 每个长度 ≥ 95%，新老镜像对比齐全 | json |
| A9 | E4 新镜像 PPL 更低 | json |
| A10 | E5、E6 一致 | json |
| A11 | E7 达标 | json |
| A12 | E8 达标 | `vllm bench serve` 原始输出 |
| A13 | E9 浸泡通过，GPUStack 配置原文中是 mp，follower 日志里有 `headless multiproc executor` | 日志 + 配置 |
| A14 | 镜像只覆盖 §4 允许的 vllm 文件 | 镜像内 `pip show -f` + diff |
| A15 | 参考实现不 import vllm，也没有照抄 Triton/Ampere 路径 | 代码评审（验收方执行） |

---

## 10. 风险与处置

| # | 风险 | 处置 |
|---|---|---|
| R1 | 新基座 KV 规划不接受 DSA bf16 + HCA fp8 混合（M0-4） | 停下来报告。候选方案（需要验收方批准后才能做）：DSA 和 HCA 都用 bf16，按 E8 重新评估容量 |
| R2 | L3 的 top-k 差异超出门槛 | 先看分数分布：如果只是并列位置不同，换成"参考分数下 top-k 覆盖的分数质量 ≥ 0.995"这一指标，并写进 REPORT；如果不是并列造成的，查量化和 hadamard（U2/U3） |
| R3 | indexer 在 128K 以上的 prefill 显存峰值过高 | 用 `VLLM_DSV4_LOGITS_ROW_CHUNK` 控制分块，不要改算法 |
| R4 | 性能达不到 E8 | 先打开 fork 已有的 `VLLM_INDEXER_QUERY_SHARD`（TP 内切分 indexer 查询）；内核调优另开工单，但**不许以牺牲 L1–L5 为代价** |
| R5 | DSpark 下 E6 不一致 | 先对比 `decode_lens > 1` 情况下的 U4；不许关掉 DSpark 交差 |
| R6 | 新基座 mp 起不来 | 先核对 §5.7 的启动方式，再看 follower 日志；不许改回 ray |

## 11. 明确禁止

- 关闭或绕过校验（`validate_configuration → []`、`_check_sink_backend → None`、`except Exception: return`）。
- 跳过 checkpoint 张量，或者让参数保持未初始化。
- 在参考实现里 import vllm，或者照抄 Triton/Ampere 路径。
- 用历史数字顶替同一时间窗口的参照组。
- 修改插件源码；覆盖 §4 列表以外的 vllm 文件。
- 改成 ray、降级成短上下文版本、把 DSA 层再换回 HCA 类。
