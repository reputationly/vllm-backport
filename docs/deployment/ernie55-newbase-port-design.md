# ERNIE-5.5 插件迁移到新基座（rc5 / fork 12-02+）：设计、开发与验收规范

> 用途：给开发 Agent 的**开发 + 测试文档**；验收方按 §8 逐项核对，证据不全一律视为未通过。
> 前置阅读：[`gpustack-ernie55-plan.md`](gpustack-ernie55-plan.md)（§6 实施记录）、[`ernie55-port/DEPLOY-INT8.md`](ernie55-port/DEPLOY-INT8.md)。
> 以下结论基于仓库源码 `b5558c8f`（老基座，镜像 `arm64-sm80-20261021-1441-b5558c8f`）与
> `0ba926a0`（新基座，镜像 `arm64-sm80-dsv41-rc5-20261207-0ba926a0`）的逐行对比；
> 与本设计相关的 `vllm/models/deepseek_v4/**` 在 `d23f1e12bd` 与 `0ba926a0` 之间没有差异。
> 开发前必须先用 §5 P0 的命令在**镜像内**复核一遍。

> **2026-12-08 更新**：§2 "范围外：真正的 DSA" 与 §4.2 里的 `Ernie5_5DSA_Ampere` 已被 [`ernie55-dsa-sm80-design.md`](ernie55-dsa-sm80-design.md) 取代（DSA 层恢复插件原生结构，走 sink-capable `TRITON_MLA_SPARSE`）。HCA 部分（§3、§4.2 的 HCA 类、§4.3）仍然有效。

---

## 1. 结论

| 问题 | 结论 |
|---|---|
| 第 7 条是"改名"吗？ | **不是。** `_prepare_and_attn_fn` 是老基座给 MRv1 选"宽 eager 区"的间接层；新基座删掉了 MRv1（`aac1b2a4f3` *[Core] Remove Model Runner V1 #63373*），这层间接也就没了，现在直接调 `_prepare_and_attn`。 |
| 只改这一处够吗？ | **不够，而且只改这一处会出一个不报错的数值 bug。** 新基座的 Ampere `forward_mqa` 会**就地完成 inverse RoPE**（`f9dce295c9` #57451；`rocm.py` `rocm_inverse_rope_rows_`），所以它的 `_o_proj` 调 `rocm_inv_rope_einsum(..., inverse_rope=False)`。老 `rc5_compat` 自己重写了 `_o_proj`，用的是默认 `inverse_rope=True`。照搬到新基座 → **inverse RoPE 做两次**。服务能起，输出看起来也像回事，但 HCA 37 层全错。 |
| 正确做法 | **不再重写 `forward` / `_o_proj` 的数学部分**，只在基类留出的两个接缝插 ERNIE 特有的算子：`_split_qkv_and_norm` 之后算 `o_gate`，`_o_proj` 之前做 VHA，`wo_b` 输入乘门控。其余（buffer 分配、`_prepare_and_attn`、inverse RoPE、wo_a einsum）**全部继承基座**。这样同一份适配代码**新老基座都能用**（§4.2 有推导）。 |
| 工作量 | **范围是有限的**，并不是"重写注意力适配层"：核心改动是 1 个文件（`ernie_compat`）里约 60 行的注意力适配，加上给已有 12 个补丁/垫片做条件门控（共约 150–300 行 diff），再加打镜像。**真正的成本在验证**：需要约 8 次 4 节点 16 卡的整模型拉起（见 §6）。风险都集中在"不报错但算错"的地方，所以验收以**数值对拍 + 负对照**为主。 |
| 和 GPUStack mp 卡点的关系 | 两件事是独立的。mp 卡点有一个很可能成立的假设（见 §5 P0-3），验证只需要一次拉起，**应该先做**。 |

---

## 2. 范围

**范围内**
1. 把 `vllm_ernie`（11-24 版，原样不改源码）+ 兼容层迁到新基座镜像上，跑 **experts_int8 / TP4×PP4 / fp8 KV / DSpark(3)**，和老基座镜像 `arm64-sm80-ernie55-20261208b` 等价。
2. 现有垫片/补丁逐个改成"**按特征检测生效、可重复执行、启动日志里报告状态**"（§4.3）。
3. 新镜像：`swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-ernie55-newbase-<YYYYMMDD>-<shortsha>`。
4. 按 GPUStack 原样参数（`vllm serve … --distributed-executor-backend mp --nnodes 4 --node-rank i --headless`）做 4 节点验证。

**范围外（不做，也不要顺手改）**
- **真正的 DSA（indexer top-k）在 Ampere 上的实现。** 现状（新老基座都一样，代码可证）：`rc5_compat` 把 DSA 层绑成 `Ernie5_5HCA_Ampere` 的子类，`compress_ratios[l] = -2` 会让 `compress_ratio = max(1, -2) = 1`，于是 DSV4 基类**不建 indexer、也不建 compressor**（`attention.py`：`if self.compress_ratio == 4` 才建 indexer），这 6 层实际只跑 **128 窗口 SWA + sink**；checkpoint 里的 `attn.indexer.*` 被 `patch_loader` 跳过（`KeyError: layers.14.attn.indexer.k_norm…` 就是这么来的）。本次验收口径是"**与老基座一致**"，这个偏差单独立项。
- W4/FP8/MXFP4 权重、Mooncake KV connector、EP、修改 gpustack 仓库。

---

## 3. 新老基座的契约差异（都已经核对过源码）

| # | 位置 | 老基座 `b5558c8f` | 新基座 `0ba926a0` | 对 ERNIE 的影响 | 处置 |
|---|---|---|---|---|---|
| D1 | `DeepseekV4Attention.__init__` | `self._prepare_and_attn_fn = _prepare_and_attn` 或 `_prepare_and_attn_eager`（MRv1） | 两者都删掉，`forward` 直接调 `self._prepare_and_attn` | `rc5_compat` 的 HCA `forward` 报 `AttributeError`（即第 7 条） | §4.2：不再自写 `forward` |
| D2 | `DeepseekV4Attention.forward` | 自己分配 `o_padded`，调 `_o_proj(o[:, :n_local_heads])` | 用 `_alloc_attn_out()` 分配（可能返回 `QuantizedActivation`），切片后调 `_o_proj` | 自写 `forward` 会绕过这个 hook | §4.2：继承 |
| D3 | Ampere/ROCm `forward_mqa` | 不做 inverse RoPE | **就地 inverse RoPE**（`rocm_inverse_rope_rows_`，条件是 `_wo_a_fp8_weight is None`，Ampere 上恒成立） | **静默数值错误的来源** | §4.2：`_o_proj` 交给基类 |
| D4 | Ampere/ROCm `_o_proj` | `rocm_inv_rope_einsum(...)`（自己做 inverse RoPE） | `rocm_inv_rope_einsum(..., inverse_rope=False)` | 同 D3 | 同上 |
| D5 | `DeepseekV4AmpereMLAAttention` | 只设 `backend_cls` | 显式写了 `forward = DeepseekV4Attention.forward`、`_prepare_and_attn = DeepseekV4Attention._prepare_and_attn`，并恢复 aux streams | ERNIE mixin 在 MRO 里排第一，它的 **Hopper `forward`（`deep_gemm_fp8_o_proj`）会盖掉基座的 forward** | §4.2：在类体里写 `forward = AmpBase.forward` |
| D6 | `compress_ratio` 来源 | `config.compress_ratios[layer_id]` | `config.layer_types[layer_id]` + `config.compress_rates`（`b965ee564d` #61392） | 已由 `patch_layer_types.py` 处理 | 保留，加门控 |
| D7 | `build_deepseek_v4_rope` | 压缩层：`apply_yarn_scaling`（默认 True）→ yarn，否则 llama_scaling | 压缩层：`attention_factor == 1.0` → llama_scaling，否则 yarn（`2bdae2a5a8` #57563） | 如果 ERNIE 的 `rope_scaling` 里有 `apply_yarn_scaling: false`，**HCA 层的 RoPE 会被悄悄换掉** | §5 P0-2 dump 并对比 |
| D8 | `wo_a` 类型 | `ColumnParallelLinear` | `DeepseekV4GroupedWoA`（是 `ColumnParallelLinear` 的子类） | mixin 会把 `wo_a` 换成普通 `ColumnParallelLinear`；einsum 路径不受影响 | 换的时候保持同一个类（§4.2） |
| D9 | MRv1 | 有 | **已删除**，只剩 MRv2 | DSpark/CUDA graph 都走 MRv2 路径 | §6 T5/T6 实测 |
| D10 | `SharedHead(defer_lm_head=)` | 没有这个参数 | **原生支持** | `rc5_compat._patch_shared_head` 会**无条件**丢掉这个参数，导致 MTP 头多建一个 `ParallelLMHead` | 门控：只在参数缺失时生效 |
| D11 | `ParserEngineConfig.wait_for_reasoning` | 没有 | **原生支持** | `patch_parser.py` 会删掉 `wait_for_reasoning=thinking`，**在新基座上改变推理解析行为**；现行 `install.sh` 无条件打这个补丁 | 门控：字段存在时**不打** |
| D12 | mHC tilelang 句柄（`_hc_prenorm_gemm_outputs`、`MhcPreBigFuseTileLangKernel` 等） | 缺 | **原生具备**（函数签名与老基座逐参数一致） | `_patch_fork_kernels` 自然变成 no-op；但插件的 `_register_mhc_warmup` 这时会拿插件的参数去调**真的** `register_warmup` | §6 T3 实测；失败按 §9 R4 回退 |
| D13 | C128 compressor 的 CUDA graph skip | 需要插件的 `Ernie5_5Compressor` | 基座已修（`877f6df889` #59709） | `Ernie5_5Compressor` 变成多余但无害 | 保留不动 |
| D14 | `mtp_validation` 模块 | 有 | 已删除 | 插件 `mtp.py` import 失败 | 保留 shim，加门控 |

---

## 4. 设计

### 4.1 原则

1. **继承，而不是复刻。** 基座里的数学（buffer、inverse RoPE、wo_a einsum、stream 编排）一行都不抄。ERNIE 只在接缝处插自己的三个算子：`o_gate`、VHA、门控乘法。
2. **一份 payload 同时支持新老基座。** 这样才能在老镜像上先证明"重构没有引入回归"（§6 T2），再把问题收窄到"基座漂移"上。
3. **默认 fail-closed。** 在 sm8x 上，任何"本该生效"的补丁如果 import 或锚点失败，直接 `raise`，不许像现在这样 `except Exception: return` 静默跳过。只有"特征检测判定不需要"才允许跳过。
4. **每个补丁打印一行状态**：`[ernie-compat] <name>: applied|skipped(<reason>)`。验收要对着 §8 的期望表逐行核对。

### 4.2 注意力适配（替换 `rc5_compat._patch_hca_ampere` 与 `_patch_dsa_to_ampere`）

下面是要实现的接口和结构；开发方可以调整写法，但**语义和接缝位置不能变**：

```python
def _patch_ampere_attention() -> None:
    import torch
    import vllm_ernie.models.ernie5_5.nvidia.attention as A
    import vllm_ernie.models.ernie5_5.nvidia.model as M
    from vllm.models.deepseek_v4.ampere.ampere_sparse import (
        DeepseekV4AmpereMLAAttention as AmpBase,
    )

    class Ernie5_5HCA_Ampere(A.Ernie5_5HCAAttentionMixin, AmpBase):
        # The mixin's forward is the Hopper path; use this fork's own forward.
        forward = AmpBase.forward

        def __init__(self, vllm_config, prefix, **kwargs):
            super().__init__(vllm_config, prefix, **kwargs)
            self._ernie_gate = None
            self.wo_b.register_forward_pre_hook(self._ernie_apply_o_gate)

        def _split_qkv_and_norm(self, qr_kv):
            qr, qr_scale, kv = super()._split_qkv_and_norm(qr_kv)
            if qr_scale is not None:
                raise RuntimeError("ERNIE o_gate needs the bf16 q-lora activations")
            self._ernie_gate = self.o_gate(qr)
            return qr, qr_scale, kv

        def _o_proj(self, o, positions):
            if not isinstance(o, torch.Tensor) or self._wo_b_scale is not None:
                raise RuntimeError("ERNIE o_proj needs the bf16 einsum + wo_b path")
            return super()._o_proj(self.vha(o), positions)

        def _ernie_apply_o_gate(self, module, args):
            (z,) = args
            return (z * torch.sigmoid(self._ernie_gate).view_as(z),)

    class Ernie5_5DSA_Ampere(Ernie5_5HCA_Ampere):
        def __init__(self, vllm_config, prefix="", topk_indices_buffer=None,
                     swa_topk_buffer=None, aux_stream_list=None, **kw):
            super().__init__(vllm_config, prefix=prefix,
                             topk_indices_buffer=topk_indices_buffer,
                             aux_stream_list=aux_stream_list)
            assert self.compress_ratio == 1 and self.indexer is None  # §2 known gap

    A.Ernie5_5HCA_Ampere = Ernie5_5HCA_Ampere
    A.select_ernie5_5_hca_cls = lambda kv_cache_dtype: Ernie5_5HCA_Ampere
    M.select_ernie5_5_hca_cls = A.select_ernie5_5_hca_cls
    M.Ernie5_5DSAAttention = Ernie5_5DSA_Ampere
```

**为什么这样在新老基座上都对**（验收会逐条核对）：

- `forward = AmpBase.forward`：老基座上它等于老的 `DeepseekV4Attention.forward`（走 `_prepare_and_attn_fn`），新基座上等于新的。两个 forward 都会调 `self._split_qkv_and_norm(qr_kv)`，再调 `self._o_proj(o[:, :n_local_heads], positions)`。
- VHA 只沿 head 轴混合；inverse RoPE 对每个 head 用同一个按位置的旋转，是线性的，**两者可交换**。所以：老基座（`_o_proj` 里先做 inverse RoPE）和新基座（`forward_mqa` 里已经做过）都可以"先 VHA 再交给基类 `_o_proj`"，结果都准确。插件原来的 Hopper 路径也是在 inverse RoPE 之前做 VHA。
- 门控：老 `rc5_compat` 在 einsum 之后、`wo_b` 之前乘 `sigmoid(gate)`；这里用 `wo_b` 的 forward pre-hook 放在完全相同的位置。这个插件模型没有 `torch.compile`，hook 在 CUDA graph 捕获期间按普通 Python 执行。
- `_wo_b_scale is not None` 只在 aiter 预洗牌路径出现（会绕过 `wo_b` 模块，hook 就不会触发），所以显式拒绝。
- mixin 替换 `wo_a` 时：如果原来的 `self.wo_a` 是 `DeepseekV4GroupedWoA`，就构造同一个类（`n_groups=self.n_groups`、`quant_config=None`），否则保持现状。保留 `is_bmm` / `bmm_batch_size`。实现方式是在 compat 里包一层 mixin `__init__`，**不改插件源码**。

**删除**：`rc5_compat` 里自写的 `forward`、自写的 `_o_proj`，以及 `from vllm.models.deepseek_v4.amd.rocm import rocm_inv_rope_einsum`。

### 4.3 垫片/补丁门控表（实现以后，启动日志必须和"新基座期望"列完全一致）

| 名称 | 生效条件（特征检测） | 老基座期望 | 新基座期望 |
|---|---|---|---|
| `renderers.chat_utils` 别名 | `import vllm.renderers.chat_utils` 失败 | applied | skipped |
| `ToolStrictLevel` 桩 | import 失败 | applied | skipped |
| 插件 mHC facade（转发到 fork 的 tilelang 函数） | 一直生效 | applied | applied |
| fork 内核句柄补齐（逐个符号） | 符号不存在 | applied | skipped（全部） |
| HCA/DSA Ampere 适配（§4.2） | sm8x | applied | applied |
| `_patch_shared_head` | `SharedHead.__init__` 没有 `defer_lm_head` 参数 | applied | **skipped** |
| `_debug_kv_pages` / `_debug_kv_config` | 仅当 `ERNIE_DEBUG_KV=1` | skipped | skipped（生产日志里不能再出现 `[kvdbg]`/`[kvdump]`） |
| `_debug_weight_loading` | `ERNIE_DEBUG_LOAD=1` | skipped | skipped |
| `patch_layer_types` | `attention.py` 读 `config.layer_types` | skipped | applied |
| `mtp_validation` shim | `find_spec(...mtp_validation)` 为 None | skipped | applied |
| `patch_mapper`（DSA norm 别名） | 锚点存在且没打过 | applied | applied |
| `patch_loader`（跳过未定义的张量） | 同上；**新增**：加载结束打印一行 `[ernie-load] skipped N: {pattern: count}`（层号替换成 `*`） | applied | applied |
| `patch_parser` | `ParserEngineConfig` **没有** `wait_for_reasoning` 字段 | applied | **skipped** |
| `patch_renderer` | 基类没有 `_render_with_timeout` | applied | skipped |
| `patch_aux_pp` | 插件没声明 `supports_aux_hidden_states_over_pp` | applied | applied |
| `patch_dspark_npredict` | 锚点存在 | applied | skipped（新基座 `n_predict … or 1`） |
| `regpatch`（bridge + 静态注册） | 一直生效 | applied | applied |
| `mend_dist`（dist-info + entry point） | 一直生效 | applied | applied |

> 如果开发中发现某项在新基座上的实际情况和本表不同，**停下来报告**，不要自己改表。

### 4.4 RoPE 一致性探针

新增环境变量 `ERNIE_DUMP_ROPE=1`：每种 `compress_ratio`（1、128）在第一次构造时打印一行
`[ernie-rope] ratio=<r> cls=<type(rotary_emb).__name__> checksum=<float(cos_sin_cache[:8192].double().sum())>`。
同一个 checkpoint 在新老两个镜像上的这两行必须**完全一致**（checksum 相对误差 ≤ 1e-6）。

### 4.5 目录与产物（全部纳入 git）

```
docs/deployment/ernie55-port/newbase/
  baseline/            # 已归档：现网 v1 原件（rc5_compat.py、插件 tgz、评测脚本、SHA256SUMS）——只读
  ernie_compat/        # v2 源码：pyproject.toml + ernie_compat/__init__.py（含 §4.2–4.4）
  patches/             # 门控后的 patch_*.py / regpatch.py / mend_dist.sh / mtp_validation.py
  install.sh           # 幂等，用于容器内安装；最后打印 shim 状态表
  build_image.sh       # FROM <rc5 镜像的完整 digest>，COPY payload，RUN install.sh
  tests/               # §6 的测试脚本（含 negctrl_double_rope.py，仅用于测试，不进镜像）
  evidence/            # §8 要求的证据（日志只截关键段 + json 结果）
  REPORT.md            # §8 表格逐项填写
```

- 镜像要 `FROM` rc5 镜像的**完整 digest**（`docker inspect` 取，不要用 tag）。
- 不改镜像里 vllm 的源码，只允许两处例外：`regpatch` 写入的 `vllm/models/ernie55_bridge.py` 和 registry 一行，以及 `mtp_validation.py` 这个文件。

---

## 5. 开发步骤（每一步有门槛，不过门槛不进下一步）

### P0 先核对事实（开工前）

**P0-1 镜像内核对基座契约**（任意一条和期望不符就停下来报告）：

```bash
P=/usr/local/lib/python3.12/dist-packages/vllm
grep -c "_prepare_and_attn_fn" $P/models/deepseek_v4/attention.py                    # 期望 0
grep -n "inverse_rope=False" $P/models/deepseek_v4/amd/rocm.py                        # 期望 1 处（_o_proj）
grep -n "rocm_inverse_rope_rows_(" $P/models/deepseek_v4/amd/rocm.py                  # 期望 forward_mqa 里有
grep -n "forward = DeepseekV4Attention.forward" $P/models/deepseek_v4/ampere/ampere_sparse.py  # 期望 1 处
grep -n 'attention_factor") == 1.0' $P/models/deepseek_v4/common/rope.py              # 期望 1 处
grep -n "wait_for_reasoning" $P/parser/engine/parser_engine_config.py                # 期望有
grep -n "defer_lm_head" $P/model_executor/models/deepseek_mtp.py                     # 期望有
python3 -c "import vllm;print(vllm.__version__)"; docker inspect --format '{{index .RepoDigests 0}}' <image>
```

**P0-2 RoPE 配置**：`python3 -c "import json;print(json.load(open('/root/Models/ERNIE-5.5-Flash-Preview-BF16/config.json')).get('rope_scaling'))"`，把结果写进 REPORT。如果里面有 `apply_yarn_scaling: false` 而 `attention_factor != 1.0`，D7 就会生效，必须在 P4 之前报告，由验收方决定怎么处理。

**P0-3 mp 卡点假设（用老镜像 `…ernie55-20261208b` 即可，不依赖迁移）**：
- 假设：上次 mp 测试的 follower 是用 `python3 -m vllm.entrypoints.openai.api_server` 启动的（以前所有服务脚本都用这个入口），或者没加 `--headless`。这个入口（`launchers/api_server/entry.py:main`）**完全不处理 `--headless`**，永远走 `run_server`，于是 follower 上会起一个完整的 EngineCore；它的 `MultiprocExecutor` 不是 leader（`rpc_broadcast_mq is None`），第一次 `collective_rpc`（KV profiling 里的 `determine_available_memory`）就会触发 `collective_rpc should not be called on follower node`。head 会一直等 follower 的 profile 结果，最后 `Engine core initialization failed`。现象和这个推断完全吻合。
- 判定方法：查 follower 的旧日志里有没有 `Launching vLLM (v…) headless multiproc executor`。**没有这一行就说明假设成立。**
- 复测：4 个节点都用 **`vllm serve`**（GPUStack 用的就是 `vllm serve`，见 `gpustack/worker/backends/vllm.py:200`），参数和 gpustack-ernie55-plan §2.1 / §3 完全一致。
- 如果复测通过，**GPUStack 用 mp 就行，不需要 ray**。如果还是失败，把 head 和 follower 两边完整的 traceback 归档后报告。
- 附注：GPUStack 本身就支持 ray（`backend_parameters` 里写 `--distributed-executor-backend ray` 会自动起 ray-head sidecar，follower 跑 `ray start`，见 `gpustack/utils/command.py:436`、`worker/backends/vllm.py:283-356`），所以方案 A 也不需要自写 entrypoint，只需要在模型 env 里加 `VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1`。

### P1 实现 v2 兼容层（§4.2–4.5）

门槛：§6 T1 在**两个镜像**上都通过。

### P2 在老镜像上做回归（证明重构本身没有引入问题）

在老镜像上，v2 payload 和 v1 payload 做对拍（§6 T2）。门槛：近似逐位一致。**这一步不过，不许上新镜像。**

### P3 新镜像单节点冒烟（§6 T3）

### P4 新镜像 4 节点整模型对拍 + 负对照（§6 T4）

### P5 生产配置端到端（§6 T5–T7）

### P6 GPUStack 同款 mp 4 节点（§6 T8）

### P7 浸泡（§6 T9）

---

## 6. 测试要求

**统一约定**
- 节点：4 × 4×A100-40G（llm21/26/45/46），模型 `/root/Models/ERNIE-5.5-Flash-Preview-BF16`。
- **参照组（REF）** 一律是老镜像 `arm64-sm80-ernie55-20261208b` + v1 payload，**和候选组在同一时间窗口内重新测**，不能拿历史数字顶替。
- **P-config（对拍配置）**：`--quantization experts_int8 --tensor-parallel-size 4 --pipeline-parallel-size 4 --block-size 256 --kv-cache-dtype fp8 --max-model-len 65536 --max-num-batched-tokens 4096 --max-num-seqs 16 --gpu-memory-utilization 0.86 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":32}' --trust-remote-code --reasoning-parser ernie5 --tool-call-parser ernie5`，**不开投机解码**，`temperature=0`，请求串行发送。env：`VLLM_USE_BREAKABLE_CUDAGRAPH=0 VLLM_KV_CACHE_LAYOUT=BLNHC`。
- **PROD-config**：DEPLOY-INT8.md §3 的完整参数（`--max-model-len 1048576`、DSpark(3)、`--max-num-queued-*`、`--long-prefill-token-threshold 8192`）。
- 对拍数据：`tests/prompts_v2.jsonl`，**≥200 条去重后的 prompt**（中、英、代码、数学各占一部分；现在的 `gen_prompts.py` 只有 12 条在循环重复，不够）；加上 `baseline/ppl_corpus.txt` 和一段 ≥8K token 的长语料。
- 对拍指标（脚本 `tests/cmp_prompt_lp.py`，在 `baseline/cmp_lp.py` 的基础上扩展）：用 `prompt_logprobs: 5` 做 teacher forcing，**逐位置**比较：
  - `top1_agree` = 两边 top-1 token 相同的位置占比；
  - `mean_abs_dlp` = 真实下一个 token 的 |Δlogprob| 的均值；
  - `ppl_delta` = PPL 相对变化。
  - 再加上 `cmp_lp.py` 原有的最后位置 top-1 / KL(top-5)。

| ID | 测试 | 镜像 | 通过标准 | 证据 |
|---|---|---|---|---|
| **T1** | 导入与绑定（容器内，不加载模型）：`load_general_plugins()` 之后断言：`M.select_ernie5_5_hca_cls("fp8").__name__=="Ernie5_5HCA_Ampere"`；`M.Ernie5_5DSAAttention.__name__=="Ernie5_5DSA_Ampere"`；`Ernie5_5HCA_Ampere.forward is DeepseekV4AmpereMLAAttention.forward`；`"_o_proj"` 和 `"_split_qkv_and_norm"` 都在 `Ernie5_5HCA_Ampere.__dict__` 里；`Ernie5_5HCA_Ampere.forward is not Ernie5_5HCAAttentionMixin.forward`（确认 Hopper forward 已被盖掉）；shim 状态行与 §4.3 对应列**完全一致** | 新 + 老 | 全部断言通过 | `evidence/T1-{old,new}.log` |
| **T2** | 重构回归：老镜像 v1 payload 与 v2 payload，P-config，对拍 | 老 | `top1_agree ≥ 99.5%`，`mean_abs_dlp ≤ 0.01`，`ppl_delta ≤ ±0.2%`；`[ernie-load] skipped` 摘要两边完全相同 | `evidence/T2/*.json` + `cmp.txt` |
| **T3** | 单节点冒烟：`tiny_mixed.json`（HCA+DSA 混合）+ `--load-format dummy`，eager 和 FULL_DECODE_ONLY 各跑一次；`/v1/completions` 返回 200；带上 `ERNIE_DUMP_ROPE=1` | 新 | 两种模式都正常出 token；没有 traceback；`_register_mhc_warmup` 不报错（报错就按 §9 R4 处理并记录） | `evidence/T3/` |
| **T4a** | 整模型对拍：REF vs 新镜像 v2，P-config | 两边 | `top1_agree ≥ 95%`，`mean_abs_dlp ≤ 0.05`，`ppl_delta ≤ ±1%`，最后位置 KL(top-5) ≤ 0.02；两边 `[ernie-rope]` 行一致；`[ernie-load] skipped` 摘要两边一致 | `evidence/T4a/` |
| **T4b** | **负对照**：在一个临时容器里用 `tests/negctrl_double_rope.py` monkeypatch 新镜像：在 `_o_proj` 调 `super()` 之前，对 `o` 再做一次 `rocm_inverse_rope_rows_`（模拟 D3/D4 的 bug）。用 T4a 同样的流程对拍 | 新（临时） | **必须不通过** T4a 的门槛（预期 `top1_agree` 明显低于 95%）。如果它也"通过"了，说明对拍手段没有区分力，T4a 作废 | `evidence/T4b/` |
| **T5** | PROD-config 启动：`startup=1`；`GPU KV cache size`；后端日志里有 `TRITON Int8 MoE backend`；冒烟 4 题（`13*17`→221、`2+2`→4、中国首都→北京、Capital of Japan→Tokyo） | 新（REF 同测） | KV tokens ≥ REF × 0.95（历史 REF 是 2,389,241）；冒烟 4/4 | `evidence/T5/` |
| **T6** | 质量与投机解码：`baseline/pv_eval_int8.py`（22 题，改成用参数传 BASE/MODEL），思考开/关各跑一次；DSpark 接受率（`/metrics` 里的 `spec_decode_num_accepted_tokens / num_draft_tokens`）；另外每个镜像都在 DSpark 关闭的情况下再跑一遍 22 题 | 两边 | 新 ≥ REF − 1 题，且 ≥ 18/22；DSpark 接受率 ≥ REF × 0.9；开/关 DSpark 的得分差 ≤ 1 题 | `evidence/T6/` |
| **T7** | 长上下文与性能：512K 和 1M 冷 prefill（TTFT、tok/s）；单流 decode（关闭思考，512 输出）；conc=16 吞吐；needle（128K/512K，深度 10%/50%/90%，各 3 次） | 两边 | 都成功不 OOM；TTFT ≤ REF × 1.05；decode / 并发吞吐 ≥ REF × 0.95；needle 命中数 ≥ REF | `evidence/T7/` |
| **T8** | GPUStack 同款 mp：4 节点 `vllm serve … --distributed-executor-backend mp --nnodes 4 --node-rank i --master-addr <head> --master-port <p> [--headless 仅 follower]`，env 和 plan 附录 B 一致（不接 Mooncake） | 新 | head `Application startup complete`；3 个 follower 都有 `headless multiproc executor` 日志；T5 冒烟 4/4；22 题 ≥ 18 | `evidence/T8/{head,f1,f2,f3}.log` |
| **T9** | 浸泡 30 分钟：conc 8–16，长短请求混合（1K–64K 输入），思考开/关混合 | 新 | 0 个 5xx；没有 worker 死亡；`nvidia-smi` 显存不持续增长（结束与开始相比 ≤ +1 GiB/卡） | `evidence/T9/` |
| **T10**（建议做） | inverse-RoPE 约定的单元测试：随机 `o`、`positions`，验证 `einsum(inverse_rope=True)(o) ≈ einsum(inverse_rope=False)(rows_(o))`，同时验证"做两次"会明显偏离 | 新 | 前者相对误差 ≤ 1e-2，后者 ≥ 1e-1 | `evidence/T10.log` |

---

## 7. 交付物

1. §4.5 目录下的全部源码和脚本（git 跟踪；`baseline/` 不许改）。
2. 新镜像 tag + 完整 digest。
3. `evidence/` 和 `REPORT.md`：§8 每一行都要填"结果 / 证据路径 / 是否通过"。
4. 最终可直接复制的 4 节点启动命令（mp），以及给 GPUStack 的 `backend_parameters` + env 清单。

---

## 8. 验收标准（验收方逐项核对；任何一项缺证据都算不通过）

| # | 项 | 门槛 | 阻塞？ |
|---|---|---|---|
| A1 | P0-1 七条 grep 结果 + 镜像 digest + vllm 版本 | 和期望一致 | 是 |
| A2 | P0-2 `rope_scaling` 原文；T3/T4a 的 `[ernie-rope]` 两边一致 | 一致 | 是 |
| A3 | P0-3 结论：假设成立/不成立 + 证据 | 有明确结论 | 是 |
| A4 | T1 新老镜像都过；shim 状态和 §4.3 完全一致 | 全过 | 是 |
| A5 | T2 重构回归 | 达到门槛 | 是 |
| A6 | T4a 整模型对拍 | 达到门槛 | 是 |
| A7 | T4b 负对照 | **不通过**门槛 | 是 |
| A8 | T5 KV / 冒烟 | 达到门槛 | 是 |
| A9 | T6 质量 / DSpark | 达到门槛 | 是 |
| A10 | T7 长上下文 / 性能 | 达到门槛 | 是 |
| A11 | T8 mp 4 节点 | 通过 | 是 |
| A12 | T9 浸泡 | 通过 | 是 |
| A13 | 生产日志里没有 `[kvdbg]`/`[kvdump]`/`[lw]`；每个 shim 恰好一行状态 | 是 | 是 |
| A14 | diff 审查：`rc5_compat` 里自写的 `forward`/`_o_proj` 已删除；插件源码没改；vllm 源码只有 §4.5 允许的两处例外 | 是 | 是 |
| A15 | T10 | 建议 | 否 |

阈值调整：如果开发方认为某个阈值不合理，**附上数据向验收方申请**，不能自己放宽。

---

## 9. 风险与回退

| # | 风险 | 怎么发现 | 处置 |
|---|---|---|---|
| R1 | inverse RoPE 做两次或漏做 | T4a / T4b / T10 | §4.2 交给基类处理；不许自写 |
| R2 | RoPE 类型规则变化（D7） | P0-2 / `[ernie-rope]` | 报告验收方；可选方案是在 config shim 里规范 `attention_factor`，必须对 T4a 有效 |
| R3 | MRv2 下 DSpark + PP4 的行为和老基座不同 | T6 接受率 / 开关 DSpark 得分差 | 先用无投机解码的配置上线，DSpark 单独排查 |
| R4 | `_register_mhc_warmup` 调真实 tilelang 内核失败 | T3 | 在 compat 里只把**这三个 warmup 句柄**换成 NoOp（运行时内核不动），记入 REPORT |
| R5 | 新基座不再需要 `VLLM_KV_CACHE_LAYOUT=BLNHC`，或者设了反而出问题 | T5 | 有/无各启动一次，结果写进 REPORT；默认保留 |
| R6 | mp 复测仍然失败 | T8 | 退回到 GPUStack 原生 ray 路径（§5 P0-3 附注）；mp 问题单独立项 |
| R7 | 新镜像任何阻塞项不过 | — | 线上继续用 `arm64-sm80-ernie55-20261208b`；新镜像不替换 |

---

## 10. 明确禁止

- ❌ 在新基座上照搬老 `_o_proj`（`rocm_inv_rope_einsum` 不带 `inverse_rope=False`），或者自写 `forward`。
- ❌ 在新基座上打 `patch_parser.py`（会改变推理解析行为）、无条件吞掉 `defer_lm_head`。
- ❌ `except Exception: return` 式地静默跳过"本该生效"的补丁。
- ❌ 多节点用 `python3 -m vllm.entrypoints.openai.api_server`（它不认 `--headless`）。
- ❌ 拿历史数字当 REF；跳过 T2 或 T4b；在 T2 没过的情况下上新镜像。
- ❌ 修改 `baseline/`、插件源码、gpustack 仓库。
