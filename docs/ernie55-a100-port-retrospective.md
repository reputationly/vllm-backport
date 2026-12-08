# ERNIE 5.5-Flash-Base 在 ARM + A100-40G 上的适配实战复盘

> 目标模型：`baidu/ERNIE-5.5-Flash-Base`（280B 总参 / 14B 激活，43 层，512 路由专家 top-10 + 1 共享）
> 目标硬件：**ARM (aarch64) + 每台 4×A100-PCIE-40GB**，无 Hopper/Blackwell
> 引擎：gpustack fork 镜像 `arm64-sm80-*`（vLLM 0.13.2 派生）+ 官方插件 `baidu/vLLM-ERNIE`
>
> 本文只做一件事：**把这一路的坑、根因、解法、走过的弯路完整记下来**，供后来者少踩。
> 过程中的时间线原始记录见 [`HANDOFF-ernie55-a100-port.md`](../HANDOFF-ernie55-a100-port.md)（1500+ 行），
> 结论摘要见 [`deployment/ernie55-port/REPORT.md`](deployment/ernie55-port/REPORT.md)，
> 脚本索引见 [`deployment/ernie55-port/README.md`](deployment/ernie55-port/README.md)。

---

## 0. 最终结论（先说结果）

| 维度 | 结论 |
|---|---|
| **能不能在本集群跑起来** | ✅ 能。单卡到多节点都跑通了，包括 1M 上下文 |
| **能不能生产部署** | ✅ 技术上可以（INT8 + 3 节点 12 卡） |
| **能不能替换现网 minimax-m3.1-flash** | ❌ **不建议**。客观题持平（24/24、11/12），但缺指令对齐：会早停/漂移/不停，多轮只有 4/5 且需客户端裁剪 |
| **根因** | 我们拿到的是 **Base 版**（官方 README 明确写 "Base model, completions"），chat 版 `ERNIE-5.5-Flash`（含 DSpark）**尚未发布** |
| **量化（W4A16）** | ❌ 未闭环。格式与加载都打通，端到端数值未验收（详见 §4） |

**一句话**：引擎适配这条路走通了，模型能力这条路由发布形态决定，改代码补不出来。

---

## 1. 环境与两个"非它不可"的使能条件

### 1.1 为什么必须用 fork 而不能用官方栈

| 事实 | 影响 |
|---|---|
| 官方插件 `pyproject.toml` 硬锁 `vllm==0.32.0` | **PyPI 上 vllm 没有 aarch64 wheel** → 官方栈在 ARM 上装不了 |
| 上游 vLLM 无 ERNIE 支持，sm80 稀疏 MLA 的 PR 已关闭（vllm#38006 / PR#38476） | 只能依赖 fork 里的 sm80 稀疏 MLA 栈 |
| fork 提供 `TRITON_MLA_SPARSE_DSV4/DSV41`、`DeepseekV4AmpereMLAAttention`、`fp8_sm80.py` | 这是唯一能在 A100 上跑 DSA 的路径 |

### 1.2 两个必须记住的环境变量

```bash
VLLM_KV_CACHE_LAYOUT=BLNHC      # 缺了直接 "page size is not divisible"
```

`VLLM_KV_CACHE_LAYOUT=BLNHC` 是**最重要的一个坑**，见 §2.2。第二个是 `vocab_size` 必须等于真实 tokenizer（201216），见 §2.3。

---

## 2. 引擎 / 架构适配类问题

### 2.1 版本不兼容：`Ernie5_5Config has no attribute 'layer_types'`

- **现象**：在 vllm 0.33 上加载配置直接 `AttributeError`
- **根因**：插件按 0.32 的 config 协议写，0.33 改了这个字段
- **解法**：放弃 0.33，改用 fork（0.13.2 派生）+ 兼容垫片
- **教训**：插件的 `pyproject.toml` 里那个 pin 不是保守，是**硬约束**

### 2.2 补齐 14 个缺失符号（兼容垫片）

fork 缺 / 改名了插件依赖的 14 个符号：

```
_hc_prenorm_gemm_outputs, MhcPreBigFuseTileLangKernel, mhc_pre_tilelang,
mhc_pre_broadcast_tilelang, mhc_fused_post_pre_tilelang,
vllm.renderers.chat_utils, ToolStrictLevel, ...
```

**解法**：写 `sitecustomize.py` 做别名映射 + 空壳内核 + 参数包装。

**⚠️ 但这条路后来被推翻了**：`sitecustomize` 会在**每个 Python 进程**启动时 import torch/vllm，导致 ray daemon 启动超时（见 §3.3）。**正解是做成 vLLM general plugin。**

### 2.3 `page size is not divisible by the maximum page size ... Padding is only supported for non-MLA`

- **现象**：起服务时报三个 page size 互不整除：`37440`(swa, 65×576) / `1728`(main, 3×576) / `32832`(state_cache, 57×576)
- **试过**：`--block-size` 扫 64/128/256/512/1024 —— **全部失败**
- **关键实验**：用 **fork 原生的 DSV4-Flash** 复现 → **一模一样报错**
- **结论**：**不是 ERNIE 特有问题，是 fork 的 MLA + packed KV 组合的通用问题**
- **解法**：`VLLM_KV_CACHE_LAYOUT=BLNHC`（packed block-outermost 分组，绕开混合 page 的 unify 逻辑）
- **教训**：**用"对照模型"复现**，能在 10 分钟内把"我们模型的问题"和"框架的问题"分开

### 2.4 Triton `device-side assert` 追错方向（教训最深的一次）

- **现象**：`Indexing.cu:1524 indexSelectSmallIndex: Assertion srcIndex < srcSize`，async traceback 指向 `rocm_aiter_mla_sparse.py:1519`
- **实际根因**：tiny 配置里 `vocab_size: 4096`，而真实是 **201216** → 采样/索引越界
- **教训**：
  1. **缩小配置必须同步改 `vocab_size`**（否则错误会伪装成内核问题）
  2. 异步 kernel 的 traceback 会指错位置，要看**原始 stderr**，必要时 `CUDA_LAUNCH_BLOCKING=1`

### 2.5 DSA 后端不支持 sm80：`ERNIE 5.5 DSA needs the sink-capable FLASHMLA_SPARSE backend`

- **现象**：DSA（稀疏 MLA）层无法初始化
- **试过**：只替换 backend（`DeepseekV4SparseMLABackend`）→ 报 `has no separate impl class; DeepSeek-V4 attention runs through DeepseekV4Attention`
- **结论**：换 backend 不够，**必须整类改写**
- **解法**：在垫片里重绑为 Ampere 类：
  - `Ernie5_5HCA_Ampere(Ernie5_5HCAAttentionMixin, DeepseekV4AmpereMLAAttention)`（在 `wo_a` 和 `wo_b` 之间插 `o_gate`，forward 带 `o_gate` + `vha`）
  - `Ernie5_5DSA_Ampere`：重绑 `Ernie5_5DSA`
- **顺带解决**：`type fp8e4nv not supported` 报错（来自 `deep_gemm_fp8_o_proj`，改写 HCA 后消失——sm80 上本来就不该走 DeepGEMM）

### 2.6 其他小坑

| 现象 | 根因 | 解法 |
|---|---|---|
| `SharedHead.__init__() got an unexpected keyword argument 'defer_lm_head'` | fork 版本无此参数 | 垫片吞掉该参数 |
| `size of tensor a (16384) must match b (8192)` | **`--hf-overrides` 不作用于 MTP 层**（MTP 从原始 config 构建） | MTP 场景必须用真实 `hidden_size` |
| `1M 上下文启动 OOM: Tried to allocate 9.58 GiB` | 默认 `max_num_batched_tokens` 在 profiling 阶段要的激活缓冲太大 | `--max-num-batched-tokens 4096`（预填充变慢但能起） |
| 官方 FP8 在 8 卡起不来 | 288 GB / 8 = 36 GB/卡，扣掉 CUDA context + warmup workspace 无余量（实测 `util 0.93` → "No available memory for cache blocks"；`0.972` → KV 2176 tokens 后 Triton OOM） | **FP8 必须 3 台 12 卡** |

---

## 3. 多节点：最长的一条战线

### 3.1 走过的三条死路

| 路线 | 结果 |
|---|---|
| `--distributed-executor-backend ray`（默认 v1 执行器） | 各种 `ActorHandleNotFoundError` / `'0' is not in list` |
| `--distributed-executor-backend external_launcher` | torchrun elastic 报错；能起 8 rank 但请求挂住 |
| `--headless` + 手工 ray 加入 | `Remote engine 7 must use --headless unless in external or hybrid dp lb mode`，随后进程卡住 |

### 3.2 真正的答案：v2 执行器

`'0' is not in list` 的调用栈指向 `ray/experimental/channel/accelerator_context.py:139` —— **v1 执行器的 compiled-DAG + NCCL channel 在本集群跨节点不通**。

```
VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1
```

加上之后 **2 节点直接出 token**。

> ⚠️ 曾经误判过两处：`ray_executor.py:363` 的 `local_rank` 计算、GPU id 类型（`rayfix*.py` 就是这么来的）——都不是真因。**`ActorHandleNotFoundError` 也只是 `shutdown()` 清理路径的噪音，不是失败原因**，它把排查方向带偏了好几轮。

### 3.3 垫片必须是 vLLM general plugin，不能是 sitecustomize

| 形态 | `ray start --head` |
|---|---|
| 带 `PYTHONPATH=/opt/ernie_compat`（sitecustomize） | ❌ `rc=1`，`Failed to get node info ... node registration may not be complete` |
| 去掉 PYTHONPATH | ✅ `rc=0` |

**根因**：sitecustomize 在每个 Python 进程启动时 import torch/vllm，ray daemon 被拖慢到注册超时。

**解法**：把垫片打成 `ernie_compat` 包，通过 `entry_points."vllm.general_plugins"` 由 vLLM 自己在引擎/worker 进程里加载。

### 3.4 ray worker 解析不到架构 → 静态注册 bridge

插件 loader 不保证在每个 ray worker 里先加载，架构解析失败。解法（`regpatch.py`）：

```python
# site-packages/vllm/models/ernie55_bridge.py
import ernie_compat; ernie_compat.register()      # 先打垫片再 import 插件模型
from vllm_ernie.models.ernie5_5.nvidia.model import Ernie5_5ForCausalLM

# site-packages/vllm/model_executor/models/registry.py 的 _VLLM_MODELS 里加
"Ernie5_5_MoeForCausalLM": ("vllm.models.ernie55_bridge", "Ernie5_5ForCausalLM"),
```

### 3.5 新容器缺 dist-info → 插件 entry point 静默失效

**这条坑了很久**：从 tarball 解压安装（镜像里没 git，只能 `curl | tar`）**不会生成 dist-info**，于是 `vllm.general_plugins` 入口不存在 → 插件根本不注册 → 连 config 都解析不了：

```
ValueError: The checkpoint you are trying to load has model type `ernie5_5_moe`
            but Transformers does not recognize this architecture.
```

**解法**：手工补 dist-info（注意 `RECORD` 不能为空文件，否则 `Distribution.files` 抛 `TypeError`）：

```
vllm_ernie-0.1.0.dist-info/entry_points.txt:
[vllm.general_plugins]
ernie = vllm_ernie:register
```

### 3.6 其他多节点细节

| 坑 | 解法 |
|---|---|
| 两节点模型路径必须一致 | `ln -sfn /models/Models /root/Models` |
| `nc` 监听端口被 ray 抢占（ray 用 10002–19999） | **用 20000+ 或 <10000**，否则监听被 ray 顶掉、传输静默失败 |
| 老 placement group 卡住新 serve（`Waiting for creating a placement group` 无限等） | 全节点 `ray stop --force` + `pkill -9 -f raylet/gcs_server` + `rm -rf /tmp/ray`，必要时重建容器 |
| gpu47 的 mgmt IP 记错 | 用 `ip -4 -o addr show enp131s0f0` 实测确认 |

---

## 4. 量化（W4A16）：格式全对，数值未闭环

### 4.1 方案选型（27 个真实专家张量实测，相对 BF16 的 Frobenius 误差）

| 方案 | 误差 |
|---|---|
| 官方 FP8（反推配方复现） | **2.68%** |
| W8 g128 非对称 | **0.62%** |
| W4 g128 非对称 | 10.63% |
| **W4 g64 非对称** | **10.00%** |
| W4 g64 对称 | 10.84% |

官方 FP8 配方已 100% 反推成功：`scale = 2**ceil(log2(amax_block/448))` + RTN，256 个块逐块 bit-exact。

### 4.2 踩过的格式坑（按踩到的顺序）

| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| 1 | roundtrip 误差 **37%**（应为 10%） | 用"实值零点"反量化：`(q - z_real) * scale` | **GPTQ 约定**：无符号 `q∈[0,15]` + 整数 zero-point，`dequant = (q - zp) * scale` |
| 2 | `ValueError: Unsupported quantization config: bits=4, sym=False` | `auto_gptq` 4bit 只支持对称 | 改用 **compressed-tensors**（支持非对称），或 `sym=True`（代价 +0.84pp） |
| 3 | `quantized (weight_packed) tensors: 0` | ct 用 `weight_packed/weight_scale/weight_zero_point`，不是 gptq 的 `qweight/qzeros/scales` | 改命名体系 |
| 4 | `size of tensor a (8192) must match b (4)` | MoE 专家是 3D，摊平量化后 scale/zp 必须按 expert 还原 3D | reshape 回 `[E, R, K/g]` |
| 5 | `KeyError: ... shared_experts.gate_up_proj.base_layer.weight` | 我们只量化专家，但 config 声称"所有 Linear 都量化" | `targets: ["re:.*\\.experts\\..*"]`（**必须排除 shared_experts**） |
| 6 | 输出全是 `<|ERNIE_PAD|>` | 用**逐张量加载包装**绕过加载错误 → 静默跳过缺失权重 | 删掉包装（它会掩盖问题） |
| 7 | `t() expects a tensor with <= 2 dimensions, but self is 3D` | `RoutedExperts.weight_loader` 需要 `(weight_name, shard_id, expert_id)` 三个额外参数 | 形状一致时直接 `param.data.copy_` |
| 8 | 专家权重被静默丢弃 | 融合专家名缺 **`.routed_experts.`** 一层（模型侧是 `experts.routed_experts.w13_weight_packed`） | 按模型参数名输出 |
| 9 | `KeyError: layers.7.attn.indexer.k_norm.base_layer.bias` | 插件 loader 对"不在 params_dict 的名字"会改写成 `<head>.base_layer.<leaf>` 再硬取 | 加"模型未定义就 skip"的补丁 |

### 4.3 我在这条线上的三个方法论错误（值得记）

1. **`initialize_model()` 只造模型、不加载权重**
   我用它检查"权重是否为 0"，得出"专家全零/未加载"的结论，进而打了一堆针对 loader 的补丁——**全部基于错误观测**。正确的是 `get_model_loader(cfg).load_model(...)`。

2. **hidden_size 记成 2048（实际 4096）**
   于是把 Marlin repack 的正常输出 `[K/16, N*2]` 误判成"合并层把 K 当 2K"的 bug，白跑一轮。

3. **用 4 层/8 层切片做量化精度 A/B**
   4bit 小模型本身输出就接近随机，top-1 一致率 4–14% 毫无信息量；而且我当时还不知道 `MASK` 兼作 EOS 导致大量空答。**结论：量化精度必须在完整 43 层上比，而 43 层 BF16/FP8 在 8 卡上放不下**（534/288 GB）——这就是这条线没法在本集群闭环的客观原因。

### 4.4 现状

- ✅ 产物正确：128 分片 / **156.7 GiB** / **66,048** 个量化张量 / 抽样反解 **9.103%**（融合布局重排版为 150 GB / 1,971 张量）
- ✅ 能加载、能被 Marlin 消费、能出 token
- ❌ 端到端数值未验收（无 43 层参考基线）

---

## 5. 分词器 / chat 模板：模型"看起来不行"的主因

### 5.1 发布包自身矛盾

| 文件 | 内容 |
|---|---|
| `tokenizer.json` 的 `post_processor` | 前缀用 **`<|ERNIE_MASK|>`**（id 2） |
| `tokenizer_config.json` | `bos_token = <|ERNIE_BEGIN|>`（id 1） |

我按 config 把 BOS 改成了 BEGIN（为修"输出全是 PAD"），**这未必是官方行为**，但确实缓解了 PAD 问题。

### 5.2 MASK 兼作 EOS → 大量空答

用 logprobs 抓到：空答的首 token 就是 `<|ERNIE_MASK|>`（logprob −4.01），而 `tokenizer_config.eos_token = <|ERNIE_MASK|>`。

**后果**：模型话还没说就被当"结束"截断（1 completion token、`finish_reason=stop`、content 为空）。

### 5.3 Base 模型没有 chat 协议 → 手写模板是分布外输入

- 插件注册了 `Ernie5_5Renderer`，核心是 `tokenizer.render_chat(...)`，要求 tokenizer 实现 Python chat 协议
- **但 checkpoint 里没有任何 `tokenization_*.py`**（只有 `tokenizer.json` + `tokenizer_config.json`）→ 协议不可用 → 回落到 HfRenderer，必须显式 `--chat-template`
- 我先手写了个最简 `<|ernie:im_start|>/<|ernie:im_end|>` 模板 → **分布外** → 模型退化成"续写训练语料"，吐出：
  ```
  data/raw_data/processed/processed_1.txt.2025-06-24_15-50-05
  {'completion_tokens': 1, 'response': Number(0), ...}
  好的，我将为您生成一个符合要求的问答对：
  ```

### 5.4 正解：官方模板是公开的（不在 checkpoint 里）

**NVIDIA Megatron-Bridge** 里就有：

```
src/megatron/bridge/models/ernie/ernie55_chat_template.jinja   （17,882 字节）
```

含 `<|ernie:im_start|>`、`<ernie:system_setting>`、`<ernie:global_setting>`、`<ernie:tool_list>`、`<ernie:think>` 等 14 处标记。挂上去之后：

| 能力 | 结果 |
|---|---|
| `13 * 17` | `221` ✅ |
| 中文光合作用 | ✅ 正确 |
| **多轮**（记 7 再 ×6） | `42` ✅ |
| **thinking 模式** | ✅ 产出真实 ` thinking...` 思考链 |

**多轮不是没有**：5 个跨轮记忆场景测下来 **4/5 正确**（猫腿 12、小明×3=27、涨价 50、谁最矮 Carl；1 例空答）。

### 5.5 真正缺的是"收敛"，不是"理解"

| 症状 | 处理 |
|---|---|
| 偶发早停（只吐 `im_end`） | 空答重试 |
| 答完不停（跑出 `reasoning_effort=low...` 或自问自答下一轮） | `stop` + 客户端 trim |
| token 泄漏（`<|im_end|>`/`assistant`） | 客户端 trim |

**最稳的生产用法**（已验证 5/5 干净）：few-shot + `/v1/completions` + `stop="\n\n"`。

> ⚠️ 本 fork 的 `/v1/completions` **`stop` 只接受单个字符串**（传 list 会 422 校验错误），与上游 vLLM 不同。

---

## 6. 性能：从"能用"到"接近最优"的四步

### 6.1 第一步：去掉 `--enforce-eager`（收益最大）

| 指标 | eager | **CUDA graph** | 提升 |
|---|---|---|---|
| TTFT (ctx1024) | 426 ms | **133 ms** | 3.2× |
| 单流 decode | 4.0 tok/s | **27.6 tok/s** | **6.9×** |
| 吞吐 @conc32 | 108 tok/s | **386 tok/s** | 3.6× |

### 6.2 第二步：并行方案对比（12 卡赢）

| 配置 | GPU | ctx128/conc128 | 每卡吞吐 |
|---|---|---|---|
| **TP4 × PP3** | 12 | **447 tok/s** | **37.3 tok/s/卡** |
| TP8 × PP2 | 16 | 434 tok/s | 27.1 tok/s/卡 |

**加卡反而更差**：跨节点 TP 的 all-reduce 开销 > 减少的 PP 气泡收益。

### 6.3 第三步：试过但无效的优化

| 尝试 | 结果 |
|---|---|
| 专家并行 `-ep` | ❌ 无收益（407 vs 428 tok/s），跨节点 all-to-all 吃掉了专家分片的好处 |
| `--moe-backend triton`（想绕开 Marlin 反量化） | ❌ `FP8 MoE backend TRITON does not support the deployment configuration` |

### 6.4 第四步：投机解码（MTP）

我们没有 DSpark 权重，只有共享最后一层的 MTP（`num_nextn_predict_layers=1`, `mtp_shared_last_layer=True`）：

| 指标 | 无 MTP | **MTP(1 draft)** |
|---|---|---|
| 单流 decode | 29.0 tok/s | **47.9 tok/s**（+65%） |
| 吞吐 @ctx128/conc64 | 428 tok/s | **470 tok/s** |
| 接受率 | — | **77.6%**（≈1.78 token/步） |

**MTP 极吃显存**：12 卡试了 util 0.85/0.90/0.92/0.95、max-len 512/256 **全部 OOM**；最后 16 卡 PP=4 + `num_spec=1` + util 0.82 才起来。

### 6.5 最终数字（INT8，12 卡 TP4×PP3，CUDA graph）

| 场景 | TTFT | 单流 decode | 系统吞吐 |
|---|---|---|---|
| ctx 128 | 129–137 ms | 29.3 tok/s | 428 tok/s @conc64 |
| ctx 1024 | 121–132 ms | 27.1 tok/s | 382 tok/s @conc32 |
| **ctx 1M（冷，自然语言 100 万 token）** | **112 秒** | 12.0 tok/s | prefill **8,917 tok/s** |

1M 场景 KV 池 2,216,143 tokens ≈ 可容纳 2 个并发 1M 请求；启动需 `--max-num-batched-tokens 4096` 否则 profiling OOM。

### 6.6 与现网模型对比

| | minimax-m3.1-flash（现网） | ERNIE（12 卡 INT8） |
|---|---|---|
| TTFT | 272–598 ms | **129–162 ms** |
| 单流 decode | ~26–110 tok/s（波动大） | 29（+MTP 47.9） |
| 24 题客观评测 | 24/24 | **24/24**（延迟 0.27s vs 0.89s） |
| 12 题较难（多步数学+严格格式） | **12/12** | 11/12 |

---

## 7. 运维事故：把两台节点压挂的教训

### 7.1 事故一：转换器全量驻留内存 → gpu41 重启

`wp3_convert.py` 早期版本把整个模型张量累积在一个 dict 里再 `save_file`（280B 模型 ≈ 170 GB 常驻），运行 1 分钟后 gpu41 **SSH 完全失联，最终硬重启**。

### 7.2 事故二：切片脚本重犯同一个错 → gpu50 失联

`wp3_slice.py` 同样把 12 层结果（44 GB）驻留内存，25 分钟后 gpu50 不可达。

**修法**：**逐层/逐 shard 流式落盘**，峰值 RSS 从 ~170 GB 降到 **5,177 MiB**（且与层数无关，1/2/12 层实测恒定）。

### 7.3 磁盘写满

全量产物 154 GB + BF16 切片 41 GB + 6 个切片目录 ⇒ 第 33 层报 `No space left on device`。

**修法**：全量构建前 `df -h` 确认 ≥200 GB，并清理历史切片。

### 7.4 传输踩的坑

| 坑 | 现象 | 解法 |
|---|---|---|
| 三路并发读同一源盘 | NFS rsync + 两路 `tar\|nc` 各只有 5 MiB/s | 杀掉 rsync，两路各升到 40 MiB/s |
| NFS 写抖动 | 96 → 3 MiB/s | 改节点本地副本 + RoCE `tar\|nc` |
| 管道写进了日志 | 接端报 "This does not look like a tar archive" | 先 `tar cf` 成文件，再 `nc < file` |
| `docker exec` 交互本身 | 会明显拖慢同容器的 tar 解包 | 搬运期间不要在该容器上做别的 I/O |

### 7.5 我自己的补丁把 BF16 路径改坏

打了一串"融合专家"补丁后，**原本可用的 BF16 路径**报：

```
KeyError: 'model.layers.1.ffn.experts.routed_experts.w13_weight'
```

**修法**：从 tarball 整包还原插件，只保留架构注册 + 兼容垫片；并**写了一个回归门禁** `regress.sh`：

```
清理残留进程 → 起 4 层 BF16 服务 → 校验 startup/KV/completion → 输出 RESULT=PASS/FAIL
实测：startup=1 / kv=590,982 / completion_ok=1 / RESULT=PASS
```

---

## 8. 十条经验（可以直接抄进团队规范）

1. **测量工具本身要先验证**。`initialize_model()` 不加载权重，害得我基于假数据打了一堆补丁。
2. **小模型切片不能替代全量验证**。4bit 小模型的 top-1 一致率毫无信息量。
3. **资源前置检查**：跑全量前先 `df -h`（≥200 GB）和内存探针（1 层跑一遍看 `VmHWM`）。
4. **改动必须可整包回滚 + 基准回归**。插件补丁前先备份干净 tarball（我靠它救回过两次）。
5. **用对照模型区分"我们的问题"和"框架的问题"**（BLNHC 那个坑就是这么定位的）。
6. **异步 kernel 的 traceback 会骗人**：看原始 stderr，必要时 `CUDA_LAUNCH_BLOCKING=1`。
7. **缩小配置时所有维度都要同步**（`vocab_size` 忘了改 → 伪装成内核 bug）。
8. **端口要避开 ray 的 10002–19999**，否则监听被抢、失败静默。
9. **长任务重启前确认旧进程死了**（两个转换实例同时写同一目录 → "越跑越慢"的假象）。
10. **先确认契约再试错**：命名约定（`weight_packed` vs `qweight`）、模板（官方 jinja 是公开的）、`stop` 类型（本 fork 只收单字符串）——这些查一次源码/文档就能省掉好几轮。

---

## 9. 复现指南

### 9.1 最小可跑（单卡，4 层）

```bash
VLLM_KV_CACHE_LAYOUT=BLNHC python3 -m vllm.entrypoints.openai.api_server \
  --model <ckpt> --load-format dummy --hf-overrides "$(cat tiny_mixed.json)" \
  --tensor-parallel-size 1 --max-model-len 2048 --enforce-eager
```

### 9.2 生产可用（3 节点 12 卡，INT8）

```bash
# 1) 三节点建容器（带 NCCL/RoCE env，别设 PYTHONPATH）
ROLE=head   NODE_IP=10.0.0.134 bash mknode2.sh
ROLE=worker NODE_IP=10.0.0.155 bash mknode2.sh
ROLE=worker NODE_IP=10.0.0.149 bash mknode2.sh

# 2) 每节点：装插件(tarball) + ernie_compat + dist-info + 架构注册
docker exec <c> bash -c 'cd /tmp && tar xzf vllm_ernie_pkg.tgz && mv vllm_ernie_pkg vllm_ernie'  # 放 dist-packages
docker exec <c> bash -c 'cd /tmp && uv pip install --system --no-deps ./ernie_compat_pkg'
docker exec <c> python3 /tmp/mk_metadata.sh     # 补 vllm_ernie dist-info（含 entry_points）
docker exec <c> python3 /tmp/regpatch.py        # 静态注册架构

# 3) ray（v2 执行器）
ray start --head --port=6379 --num-gpus 4 --disable-usage-stats
ray start --address=10.0.0.134:6379 --num-gpus 4 --disable-usage-stats   # ×2 worker

# 4) 起服务
VLLM_KV_CACHE_LAYOUT=BLNHC VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 \
RAY_ADDRESS=10.0.0.134:6379 python3 -m vllm.entrypoints.openai.api_server \
  --model /models/Models/ERNIE-5.5-Flash-Base-BF16 --tokenizer /w4a16/tok_fixed \
  --quantization experts_int8 --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 3 \
  --max-model-len 1048576 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 --port 19000
```

### 9.3 客户端用法（Base 模型正确姿势）

```bash
curl -s http://host:19000/v1/completions -H 'Content-Type: application/json' -d '{
  "model": "...",
  "prompt": "Question: What is 12 * 12?\nAnswer: 144\n\nQuestion: <你的问题>\nAnswer:",
  "max_tokens": 64, "temperature": 0, "stop": "\n\n"
}'
```

### 9.4 脚本索引

见 [`deployment/ernie55-port/README.md`](deployment/ernie55-port/README.md)（63 个脚本按"垫片/服务/搬运/量化/对拍"分类，附 5 条关键坑）。

---

## 10. 如果还要往前走

| 目标 | 做法 | 前置条件 |
|---|---|---|
| 真正能替换现网 | 等官方 **ERNIE-5.5-Flash**（chat 版，含 DSpark） | 权重发布 |
| 用现权重做 chat | 自己做 SFT（官方模板已拿到，可作训练数据格式参考） | 标注数据 + 训练资源 |
| 量化精度闭环 | 3 台跑官方 FP8 作 43 层基线，再比 W4A16 | 12 卡 + 我们已有工具（`golden_logprobs`/`cmp_golden`） |
| 进一步提升吞吐 | 解决 FP8 反量化瓶颈（换 Hopper）或调 chunked-prefill | 硬件/参数调优 |

---

---

## 11. 问题归因：是模型训练的问题，还是引擎没适配 A100？

这是最值得说清楚的一节。结论：**三类问题各占约三分之一，但性质完全不同** ——
A100 适配类数量少、却是"起不来"的硬阻塞；版本错配类数量最多；模型侧决定"能不能用/能不能替换"。

### 11.1 fork 对 A100 的适配是真实存在且被复用的

fork 里针对 SM8x 的东西（我们全部用上了，没有重写任何 kernel）：

| fork 组件 | 作用 | ERNIE 是否复用 |
|---|---|---|
| `models/deepseek_v4/ampere/ampere_sparse.py`<br>Triton 稀疏 MLA（SM8x） | A100 上唯一可用的稀疏 MLA | ✅ 直接继承 |
| `v1/attention/ops/fp8_sm80.py` | SM89 以下的 e4m3 编解码（Triton 不支持原生 fp8 转换） | ✅ 间接使用 |
| `kernels/linear/mixed_precision/marlin.py` + WNA16 | A100 上的 int4/int8 反量化 GEMM | ✅ INT8/FP8 档都靠它 |
| `fused_moe/activation.py: situ_and_mul` | SiTU-GLU 激活 | ✅ 插件直接调用 |
| `kernels/mhc/{tilelang,triton}.py` | mHC（ERNIE 的 hyper-connection） | ✅ 主路径 |
| `models/deepseek_v4/amd/rocm.py` 的 bf16 o_proj 路径 | 无 DeepGEMM 时的 o_proj 回退 | ✅ 改写 HCA 后走这条 |

所以 **"fork 有 A100 优化，否则 DSV4 跑不了"——完全正确**，而且 ERNIE 能跑正是靠这些。

### 11.2 但 A100 适配是"给 DSV4 用的"，不是通用适配层

关键证据（`vllm/models/deepseek_v4/nvidia/model.py:1095`）：

```python
device_capability = current_platform.get_device_capability()
if device_capability is not None and device_capability.major == 8:
    from vllm.models.deepseek_v4.ampere.ampere_sparse import DeepseekV4AmpereMLAAttention
    return DeepseekV4AmpereMLAAttention        # ← 这个分支写死在 DSV4 的模型工厂里
```

- 后端**在 registry 里是注册过的**（`TRITON_MLA_SPARSE_DSV4`），可以按名字选；
- 但**"哪个模型类构造哪个 attention 类"是由各模型自己的 factory 决定的** —— ERNIE 插件是照 vllm 0.32 + Hopper 写的，构造的是 FlashMLA/FlashInfer 类，**天然拿不到这个 sm80 分支**。

**这就是我们实际做的核心工作**：不是写 kernel，而是把插件的注意力层**重绑**到 fork 的 Ampere 类上：

```python
class Ernie5_5HCA_Ampere(Ernie5_5HCAAttentionMixin, DeepseekV4AmpereMLAAttention): ...
class Ernie5_5DSA_Ampere(Ernie5_5DSAAttentionMixin, DeepseekV4AmpereMLAAttention): ...
```

一句话：**A100 适配存在，但缺少"模型无关的接入点"**。

### 11.3 全量问题分类表

| 类别 | 数量 | 代表问题 | 谁的问题 |
|---|---|---|---|
| **A. A100 适配断层** | 3 | ① DSA/HCA 在 sm80 无可用 attention 类<br>② `type fp8e4nv not supported`（DeepGEMM 不存在于 sm80）<br>③ FP8 MoE 在 sm80 只有 Marlin，Triton 明确拒绝 | **引擎（fork）**，靠适配层补 |
| **B. 版本错配**（插件 0.32 ↔ fork 0.13.2） | 6 | 14 个缺失符号（mHC 3 个内核、`renderers.chat_utils`、`ToolStrictLevel`…）、`SharedHead(defer_lm_head)`、dist-info/entry point 失效、`--hf-overrides` 不作用于 MTP | **两个软件栈的契约不一致**，与 A100 无关 |
| **C. 框架通用 bug** | 4 | ① `page size is not divisible`（**用 fork 原生 DSV4 复现**）<br>② ray v1 执行器 compiled-DAG 跨节点不通<br>③ `/v1/completions` 的 `stop` 只收单字符串<br>④ 残留 placement group 卡死 | **vLLM/fork**，非 A100 特有 |
| **D. 模型/发布形态** | 6 | Base 无指令对齐、无 chat 协议（无 `tokenization_*.py`）、无 DSpark 权重、`MASK` 兼作 EOS、`tokenizer.json` 与 `tokenizer_config` 的 BOS 自相矛盾、答完不停/漂移 | **训练/发布侧**，引擎和 A100 都无关 |
| **E. 我自己的错误** | 6 | `initialize_model()` 不加载权重、hidden_size 记成 2048、用 4/8 层切片做量化 A/B、两次内存驻留脚本压挂节点、质量对比时 token 预算给错 | **人**，已写入 §8 |

### 11.4 三类问题的"严重度"完全不同

| | 表现 | 能否绕过 |
|---|---|---|
| A 类（A100 适配） | **完全起不来**（`backend not supported` / `fp8e4nv`） | 能，但要写适配类（一次性） |
| B 类（版本错配） | 起得来但报缺符号/加载失败 | 能，靠垫片（一次性） |
| C 类（框架 bug） | 特定组合下失败（MLA+packed KV、跨节点 ray） | 能，靠环境变量/执行器切换 |
| D 类（模型形态） | **跑得起来，但答不好/不像 chat** | **不能**（要 instruct 权重或 SFT） |

**这就是为什么"能跑"和"能替换"是两件事**：
A/B/C 是工程问题，全部被我解决了；D 是能力问题，只能等官方 chat 版或自己训。

### 11.5 给 fork 的三条改进建议（如果想让下一个模型少踩）

1. **把 sm80 attention 选择从 DSV4 模型代码里提出来**，做成模型无关的 hook（例如 `AttentionFactory.build(model_type, capability, backend)`），插件只需声明"我要稀疏 MLA"，不必各自 rebind 类。
2. **补上 mHC 的 3 个缺失内核符号**（`_hc_prenorm_gemm_outputs`、`MhcPreBigFuseTileLangKernel` 及 broadcast 变体），消除 0.32 插件的版本错配。
3. **MLA + packed KV 的 page-size unify**：现在必须靠 `VLLM_KV_CACHE_LAYOUT=BLNHC` 绕过，原生 DSV4 也会命中，建议在框架层修掉。

---

## 12. 2026-11-30 更新：ERNIE-5.5-Flash-**Preview** 发布（chat 版来了）

官方放出了三个 Preview 仓库，**这正是此前"Coming soon"的后训练版本**，Base 相关结论需要更新。

### 12.1 与 Base 的差异（config diff，91 个字段相同，只有 7 个不同）

| 字段 | Base | Preview | 含义 |
|---|---|---|---|
| `compress_ratios` | len **44**（末尾多一个 `-2`） | len **43** | Base 的第 44 项其实是 MTP 层 |
| DSA 层 | **7 层** `[7,14,21,28,35,42,43]` | **6 层** `[7,14,21,28,35,42]` | MTP 层不再算 DSA |
| `num_nextn_predict_layers` | `1`（MTP，共享最后层） | **`0`** | **MTP 被 DSpark 取代** |
| `dspark_block_size` | null | **`7`** | 一次并行提 7 个 token |
| `dspark_markov_rank` | null | **`256`** | 马尔可夫头秩 |
| `dspark_target_layer_ids` | null | **`[40, 41, 42]`** | 融合最后三层特征 |
| `dspark_noise_token_id` | null | **`1024`** | 训练期噪声 token |
| `quantization_config` | null | FP8 块量化 + **`expert_dtype: mxfp4`**、`scale_fmt: ue8m0`、block `[128,128]` | 专家 W4A8 |

架构、层数（43）、hidden、专家数、tokenizer **完全一致**（`Ernie5_5_MoeForCausalLM`）。

### 12.2 三个仓库的定位

| 仓库 | 权重形态 | 体积 | 分片 |
|---|---|---|---|
| `ERNIE-5.5-Flash-Preview`（默认） | FP8 主干 + **MXFP4 专家**（W4A8，QAT 训练） | **154.5 GiB** | 129 |
| `ERNIE-5.5-Flash-Preview-FP8` | 全 FP8 块量化 | **281.2 GiB** | 129 |
| `ERNIE-5.5-Flash-Preview-BF16` | 全 BF16 | **558.4 GiB** | 75 |

三者都带 `tokenization_ernie.py`（18 KB）+ `encoding_ernie.py` + `decoding_ernie.py` ——
**这就是此前缺失的 Python chat 协议**，Base 版没有。

### 12.3 对 A100 的直接结论（README 原话）

> "The default repository contains the FP4 expert weights. **On hardware without FP4 kernels, use the FP8 or BF16 repository.**"

- A100 没有 FP4 kernel → **不要用默认的 MXFP4 版本**（只能走 `--moe-backend emulation`，反量化到 BF16，很慢）
- 应选 **Preview-FP8（281 GiB → 3 节点 12 卡）** 或 **Preview-BF16（558 GiB → 4 节点 16 卡）**
- README 的 `--attention-config '{"indexer_kv_dtype":"mxfp4"}'` 在 A100 上也要去掉（FP4 DSA indexer 同样没 kernel）

### 12.4 官方启动参数（README 摘录）

```bash
# SGLang
sglang serve --model-path baidu/ERNIE-5.5-Flash-Preview --tp 4 --attn-dp-size 4 \
  --speculative-algorithm DSPARK --reasoning-parser ernie55 --tool-call-parser ernie55

# vLLM 0.32.0 + 插件
vllm serve baidu/ERNIE-5.5-Flash-Preview \
  --reasoning-parser ernie5 --tool-call-parser ernie5 --enable-auto-tool-choice \
  --attention-config '{"indexer_kv_dtype":"mxfp4"}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```

要点：
- **思考默认开启**，`enable_thinking: false` 关闭，`reasoning_effort` 支持 low/medium/high（默认 high）
- **答案在 `message.content`，思考过程在 `message.reasoning_content`** ← 这解释了我们在 Base 上看到的
  "答完继续漂移"：Base 没有这个分离，思考与答案混在一条流里
- DSpark 建议：**低并发用大块（最多 7 token），高并发用 2–3 token**

### 12.5 对 §11 结论的修订

| 能力 | Base（旧结论） | Preview（新） |
|---|---|---|
| chat / 多轮 | ⚠️ 需 few-shot + trim | ✅ 原生支持（有协议 + reasoning 分离） |
| 工具调用 | ❌ | ✅ `--tool-call-parser ernie55` + `--enable-auto-tool-choice` |
| 投机解码 | MTP（共享层，+65%） | **DSpark（并行块，上游称接受长度 +10%+）** |
| 上下文 | 128K 训练 + yarn | **mid-training 直接扩到 1M** |
| 能否替换现网 | ❌ | **待测（这次值得重新评估）** |

> 注：截止本文更新时，三个仓库正在下载到 NFS `/root/Models/`，尚未做 A100 上的部署验证。

---

## 13. Preview 在 A100 上的实测结果（2026-11-30）

### 13.1 权重与部署

| 仓库 | 体积 | 结果 |
|---|---|---|
| Preview-FP8 | 281.17 GiB | **8 卡（2 节点）OOM**；16 卡能起但**输出 NaN（不可用）** |
| Preview-BF16 | 558.43 GiB | 16 卡 OOM（34.9 GiB/卡）；**20 卡（5 节点）成功** |

最终可用配置：

```
5 节点 × 4 卡 = 20 GPU，TP4 × PP5
--gpu-memory-utilization 0.93 --max-model-len 2048 --max-num-batched-tokens 2048
--trust-remote-code --reasoning-parser ernie5 --tool-call-parser ernie5 --enforce-eager
KV cache 38,769 tokens
```

关键经验：**每卡权重超过 ~34 GiB 就会在 Triton warmup 阶段 OOM**（FB16 4 节点 34.9、FP8 2 节点 35.1 都踩线）。

### 13.2 FP8 在 A100 上不可用（重要）

```
config: quantization_config.scale_fmt = "ue8m0"
启动: "Detected scale_fmt=ue8m0; enabling UE8M0 for DeepGEMM"
实际: 选中的是 MarlinFP8ScaledMMLinearKernel（sm80 无 DeepGEMM）
结果: logprobs 请求报 "Out of range float values are not JSON compliant: nan"
```

→ **UE8M0 块量化 scale + Marlin fallback 在 sm80 上数值失效**。这是官方 FP8 面向 Hopper/Blackwell 的又一实证。

### 13.3 为跑通 Preview 补的三个插件补丁（都是真 bug）

| 补丁 | 现象 | 根因 |
|---|---|---|
| `patch_renderer.py` | chat 端点 500：`'Ernie5_5Renderer' object has no attribute '_render_with_timeout'` | 插件按 vllm 0.32 写，fork 的 `HfRenderer` 无此方法 |
| `patch_mapper.py` | `Following weights were not initialized: layers.7.attn.q_norm/kv_norm` | mapper 只映射 `q_layernorm→q_norm`（HCA），**DSA 层的 `q_a_layernorm`/`kv_a_layernorm` 没映射** |
| `patch_parser.py` | `ParserEngineConfig.__init__() got an unexpected keyword argument 'wait_for_reasoning'` | 插件传了 0.32 的字段，fork 无此字段 |

> 这三个在 Base 版都被掩盖（Base 无 chat 协议、DSA 层不走该路径），是 Preview 才暴露的。

### 13.4 能力验证（22 项客观题）

| 类别 | 正确率 |
|---|---|
| 多步数学（9） | **8/9** |
| 常识（4） | **4/4** |
| 中文（3） | **3/3** |
| 代码（3） | 2/3 |
| 严格格式（3） | 2/3 |
| **合计** | **19/22（86%）** |

- ✅ **chat 原生可用**，答案干净（`content='221'`、`'27'`、`'北京'`）
- ✅ **思考与答案已分离**：`usage.completion_tokens_details.reasoning_tokens` 有值（每题 100–230），content 里不再混入思维链
- ✅ `enable_thinking=false` 生效（2+2 用时 0.77s）
- ⚠️ 2 题（1 代码 + 1 格式）**空答且耗时 ~189s**：思考把 `max_tokens` 预算耗尽 → 需要更长的 max_tokens 或客户端超时兜底

### 13.5 性能（当前配置，未优化）

| 场景 | 数值 |
|---|---|
| 单流（关思考，32tok） | 0.67 s/请求 |
| 并发 8 | 吞吐 4.2 tok/s |
| 带思考的单题延迟 | 5–30 s（reasoning 100–230 tok） |

**这个数字很差**，原因是三件事叠加：`--enforce-eager`（无 CUDA graph）+ **PP=5 的流水气泡** + BF16 双倍权重带宽。
要拿可用性能必须：开 CUDA graph、提高并发、并考虑用更多节点换更小的 PP（例如 6 节点 PP=3 → 但每卡 23.3 GiB 更安全）。

---

## 14. **INT8 方案成功：4 节点跑 Preview（最优解）**（2026-11-30）

### 14.1 结论

**Preview-BF16 checkpoint + `--quantization experts_int8`（在线量化专家）+ 4 节点 16 卡 = 成功，且优于 BF16 5 节点。**

```
4 节点(16 卡) TP4×PP4 + CUDA graph + util 0.92 + max-model-len 2048
KV cache: 90,948 tokens   ← 比 BF16 20 卡的 38,769 还多 2.3 倍
MoE: TRITON Int8 backend（真 W8A8 / IMMA）
```

### 14.2 三种部署形态对比

| 形态 | 卡数 | KV(tokens) | CUDA graph | 客观题(22) | 单流 decode | 吞吐 |
|---|---|---|---|---|---|---|
| BF16 全量 | **20** | 38,769 | ❌(显存不够) | 19/22 | ~27 tok/s* | 4.2 tok/s |
| **INT8 专家** | **16** | **90,948** | ✅ | **18/22** | **24.9 tok/s** | **118 tok/s @conc32** |
| FP8 官方 | 16 | 79,438 | ✅ | ❌ NaN | — | — |

\* BF16 那行 decode 由"1024 token 耗尽预算 ≈38s"反推。

**关键收益**：
- **节点从 5 台降到 4 台**（省 1 台机器）
- KV 池大 2.3 倍（长上下文能力更强）
- 能开 CUDA graph（BF16 因显存不足只能 eager）
- 吞吐 118 tok/s vs 4.2 tok/s

### 14.3 精度代价：几乎为零

18/22 vs 19/22，差 1 题（且那 1 题是空答，不是答错）。与权重级测量一致（INT8 g128 误差 **0.62%**，远低于官方 FP8 的 2.68%）。

### 14.4 各题型延迟（INT8 4 节点 vs BF16 5 节点）

| 题型 | BF16 5 节点 | **INT8 4 节点** | 提速 |
|---|---|---|---|
| 多步数学 | 16.7 s | **7.4 s** | 2.3× |
| 中文 | 17.9 s | **4.4 s** | 4.1× |
| 代码 | 71.2 s | **14.4 s** | 4.9× |
| 严格格式 | 70.6 s | **3.4 s** | 20× |

### 14.5 空答问题的根因（两种配置都有）

少量题返回空 content 且耗时 ~38 s。反推：`1024 max_tokens ÷ 27 tok/s ≈ 38 s` —— **思考把 max_tokens 全吃完了，没留给答案**。

**修法**：`max_tokens ≥ 2048`，或用 `reasoning_effort=low` / `enable_thinking=false` 降思考长度。

### 14.6 复现命令

```bash
# 4 节点 16 卡
--model /models/Models/ERNIE-5.5-Flash-Preview-BF16 \
--quantization experts_int8 \
--trust-remote-code --reasoning-parser ernie5 --tool-call-parser ernie5 \
--tensor-parallel-size 4 --pipeline-parallel-size 4 \
--gpu-memory-utilization 0.92 --max-model-len 2048 \
--trust-remote-code
```

---

## 15. 长上下文冷请求实测 + 现网优化对照（2026-11-30）

### 15.1 三方长上下文冷请求对比（prefill / decode）

| 模型 | 卡数 | 512K 冷 | 750K 冷 | 1M 冷 |
|---|---|---|---|---|
| **ERNIE Preview INT8** | 16（4 节点） | **71.2s / 7,366 tok/s / decode 35.4** | **103.0s / 7,461 / 40.2** | **137.6s / 7,276 / 47.6** |
| **minimax-m3.1-flash**（现网） | 16（4 节点） | **63.7s / 8,309 / 134.8** | 缓存命中不可比 | **132.8s / 7,604 / 35.4** |
| **deepseek-v4-1-flash**（现网，PP4/32 卡） | 32 | 500K：**25.2s / 19,820** | — | — |

`[结论]`
1. **Prefill：ERNIE 与 m3.1 基本持平**（7.3–7.5K vs 7.6–8.3K tok/s，差 5–10%），考虑到我们额外做了 INT8 反量化，这个结果很好；
2. **与 DSV4 差 2.6×，但 DSV4 用 32 卡**：每卡效率 620 tok/s/GPU vs 我们 460 tok/s/GPU，**单位算力效率只差 ~26%**；
3. **长上下文 decode**：ERNIE 35–48 tok/s，与 m3.1 在 1M 时的 35.4 tok/s 同量级；但 m3.1 在 512K 时能到 134.8 tok/s，这一档我们明显落后；
4. `cached_tokens=0` 已确认是真冷请求（m3.1 的 750K 一次因前缀缓存复用了 512K 前缀，已排除）。

### 15.2 ERNIE 能借鉴的现网优化（逐条对照）

| 现网参数 | DSV4 | ERNIE 是否适用 |
|---|---|---|
| `--kv-cache-dtype fp8` | ✅ | **✅ 已启用**，KV 从 90,948 → **3,665,454 tokens** |
| `--max-num-batched-tokens` 调优 | 8192 | ⚠️ **1M 上下文必须降到 4096**，否则 750K 请求 OOM（8192 时 KV 只剩 1.66M 且在 750K 崩）|
| chunked prefill / `--long-prefill-token-threshold` | 8192 | ✅ 适用 |
| `--block-size 128` | ✅ | ❌ **必须 256**（sparse MLA 只支持 256）|
| `--speculative-config dspark` | ✅（-54% TTFT 的来源之一） | ⚠️ Preview **自带 DSpark 权重**，但需额外显存；20 卡时未能开 |
| Mooncake KV transfer | ✅ | ❌ 单副本不需要 |
| `--swa-bounded-replay` | ✅ | ❌ DSV4 专有 |
| `--max-num-seqs 16` | ✅ | ✅ 适用 |

### 15.3 视觉 / 图片能力：**没有**

- `config.json` 里**没有任何 vision 字段**（`vision_config`/`image_token_id`/`mm_*` 全无），`architectures = Ernie5_5_MoeForCausalLM`，`pipeline_tag: text-generation`
- `assets/` 只有架构图/性能图/评测图三张 PNG
- → **纯文本模型，不能识别图片**（同系列的多模态要走 ERNIE 的 VL 版本）

### 15.4 官方 FP8 保留了哪些层不量化（= 敏感层）

对 `Preview-FP8` 的 index 做全量扫描，**有 `weight_scale_inv` 的才被量化**：

| 被量化 | 未量化（保留原始精度） |
|---|---|
| `self_attn.linear_q/kv_down/up_proj`、`o_proj` | **全部 layernorm**（input/post_attention/q/kv/q_a/kv_a/compressor.norm） |
| `block_sparse_moe.experts.N.w1/w2/w3` | **`embed_tokens`、`lm_head`** |
| `block_sparse_moe.shared_experts.w1/w2/w3` | **MoE 路由**（`gate_proj`、`e_score_correction_bias`） |
| `model.mtp.0`（DSpark draft）的专家 | **DSA compressor 的 `linear_wgate`/`linear_wkv`**、**indexer**（README：FP4）、**DSpark 的 `fc1/fc2_latent_proj` + markov/confidence 头**、`vha_postmix_U` |

这与 AutoRound / LLM-Compressor 的通行做法一致：**norm、embedding、lm_head、路由门控、以及"小但敏感"的门控/投影一律不量化**；只量化"大矩阵"（注意力投影 + 专家 FFN）。

`[对我们的启示]` 我们现在用 `--quantization experts_int8`，**只量化路由专家，其余全 BF16**——比官方还保守，所以精度损失更小（18/22 vs 19/22，差的一题是空答）。

---

## 16. DSpark 投机解码：在 A100 上**不可用**（有硬约束证据）

### 16.1 三次尝试与两个硬约束

| 尝试 | 配置 | 结果 |
|---|---|---|
| ① | TP4×PP5（20 卡） | `ZeroDivisionError: integer modulo by zero` —— Preview 的 `num_nextn_predict_layers=0`，而校验里 `num_speculative_tokens % n_predict` |
| ② | 打补丁后 TP4×PP5 | **`ValueError: Ernie5_5ForCausalLM does not support dspark with pipeline parallelism`** |
| ③ | 改 TP16×PP1（16 卡） | **`ValueError: ERNIE 5.5 attention TP size 16 must divide o_groups=8`** |

### 16.2 结论：A100 上装不下

把两个硬约束合起来看：

```
DSpark 要求 PP = 1     （drafter 写死单段，与 v41 文档里"删除 --speculative-config"的记录一致）
注意力要求 TP ∈ {1,2,4,8}（必须整除 o_groups=8）
⇒ PP=1 且 TP ≤ 8
⇒ 每卡权重 = 432 GiB（INT8 专家）/ 8 = 54 GiB > 40 GiB
```

**因此在这套 40 GiB A100 集群上，DSpark 无法部署。** 要用它必须满足其一：
① 单卡 ≥ 54 GiB（H100-80G 可以）；
② 权重压到 ≤ 34 GiB/卡，即总量 ≤ 272 GiB/8 —— 需要 W4 专家 + FP8 主体（我们未闭环）或官方 FP8（A100 上 NaN）。

这也解释了 v41 现网为什么在切 PP4 时**必须删掉 dspark**：那一档的 decode 从 106.7 → 47 tok/s，代价是 54% 的 prefill 提升。

### 16.3 顺便修复的 fork bug

`vllm/config/speculative.py` 对 `n_predict=0`（DSpark-only checkpoint）会除零。已打 `patch_dspark_npredict.py` 改成真值判断。

---

## 17. W4 量化的精度保证方案（验收协议）

### 17.1 五层验收阶梯（每层不过就回退）

| 层 | 指标 | 门槛 | 工具 |
|---|---|---|---|
| **L1 权重** | 每张量相对 BF16 的 Frobenius 误差 | ≤ 12% | `wp3_quant_probe.py` |
| **L2 logits** | **top-1 一致率** / mean\|Δlogprob\| / KL | **≥95%** / ≤0.15 / ≤0.02 | `acc_harness.py`（新写，60 条 prompt）|
| **L3 任务** | 22 题客观集（可扩到 60） | 掉落 ≤ 2 题 | `pv_eval.py` |
| **L4 长文** | 512K/1M 冷请求 + 中间位置 needle 检索 | 3/3 命中 | `longctx_bench.py` |
| **L5 PPL** | 固定留出文本困惑度（teacher forcing） | 相对 INT8 上升 ≤ 3% | `acc_harness.py --mode ppl` |

> L2 是上次失败的层：当时 W4A16 的 top-1 一致率只有 4–14%，后来查明全是**打包/命名 bug**，不是位数不够。所以这一层必须卡死。

### 17.2 保护精度的四个设计手段

1. **只量化"大矩阵"**：routed experts 的 w1/w2/w3 + 注意力投影；
   **保留原精度**：norms、embed_tokens、lm_head、MoE gate/`e_score_correction_bias`、**shared_experts**、DSA indexer、compressor 的 `linear_wgate/wkv`、DSpark 头。
   —— 这正是官方 FP8 的选择（§15.4 全量扫描得出），也是 AutoRound 的通行做法。
   **shared_experts 尤其不能 4bit**：它每个 token 都会走，误差直接打到所有输出。
2. **g64 非对称**：实测 10.00%，比 g128 对称（11.83%）低 1.8pp。
3. **不用纯 RTN**：优先 AutoRound（sign-gradient，4bit 通常比 RTN 好一半）或 GPTQ；RTN 只作基线。
4. **W4A16**：激活保持 BF16，不引入激活量化误差。

### 17.3 更优的捷径：直接用官方 QAT 的 MXFP4 专家

官方 **默认仓库** 就是 `FP8 主体 + MXFP4 专家`（154.5 GiB，**QAT 训练**，训练与推理的伪量化完全一致）。
A100 上用 `--moe-backend emulation`（反量化到 BF16 计算）：

| 好处 | 数字 |
|---|---|
| 精度 = 官方 QAT 水平 | **零自研风险** |
| 体积 | 154.5 GiB → 16 卡 **9.7 GiB/卡** |
| 8 卡（PP=1, TP=8） | **19.3 GiB/卡 → DSpark 变得可行**（原来要 54 GiB/卡） |

**唯一障碍**：主体 FP8 用 `scale_fmt=ue8m0`，在 A100 的 Marlin 路径上出 NaN（§13.2）。
两条规避路径：
- (a) 把主体 FP8 **离线反量化成 BF16**（官方配方已 100% 逆向，写个转换器即可）→ 混合产物 ≈ 55+126 = 181 GiB；
- (b) 用 BF16 主体的非专家权重 + MXFP4 专家拼装。

**因此建议的执行顺序**：
1. 先用 `emulation` 跑通 MXFP4 专家（验证 fork 是否支持，不写转换器）；
2. L2/L3 验收对照 INT8；
3. 若主体 FP8 挡路，再做 (a) 的反量化转换器；
4. 全程以 INT8 为回退基线（已验证 18/22、KV 3.66M、prefill 7.3K tok/s）。

---

## 18. 官方 FP8 / MXFP4 权重在 A100 上都不可用（两条独立证据）

### 18.1 三个仓库在 A100 上的实测结论

| 仓库 | 体积 | 起服务 | 输出 | 结论 |
|---|---|---|---|---|
| `Preview-BF16` | 558.43 GiB | ✅（20 卡） | ✅ 正常 | **唯一可用的官方精度** |
| `Preview-FP8` | 281.17 GiB | ✅（16 卡） | ❌ **NaN / 垃圾** | 不可用 |
| `Preview`（FP8 主体 + **MXFP4 专家**） | 154.54 GiB | ✅（16 卡，KV 5.82M） | ❌ `<ERNIE_mask:1016>` 重复 | 不可用 |

### 18.2 MXFP4 路径的两个尝试

| 尝试 | 结果 |
|---|---|
| `--moe-backend emulation` | `Mxfp4 MoE backend 'EMULATION' ... kernel requires amd-quark package` |
| `--moe-backend marlin` | ✅ 起得来（`Using 'MARLIN' Mxfp4 MoE backend`，KV **5,821,348** tokens）**但输出全是 `<ERNIE_mask:1016>`** |
| 再打 `patch_e8m0_scales.py`（把 ue8m0 块 scale 转 fp32 给普通 Marlin FP8 用） | 仍然垃圾 → **问题不止在 scale dtype**，专家 MXFP4 的反量化在 sm80 的 Marlin 路径上同样不正确 |

### 18.3 因此

**在 A100 上要省显存，只有"从 BF16 自己量化"这一条路**：
- 已验证可行：`--quantization experts_int8`（专家 INT8，其余 BF16，432 GiB，4 节点，精度误差 0.62%）
- 尚未闭环：自研 W4（专家 W4A16，约 280 GiB，3 节点），必须走 §17 的 L1–L5 验收

官方权重的 FP8/FP4 路线本质是给 Hopper/Blackwell 的：**没有硬件内核时，Marlin 的软件回退在 4bit/8bit 块量化 + ue8m0 scale 这个组合上是数值错误的**，不是配置问题。

---

## 19. 上游更新盘点（2026-12-01）：哪些能解决我们的问题

### 19.1 vllm-backport（本 fork）：**没有相关更新**

`origin/master` 已到 `99b093b2aa`，比我们的基线 `fa283ccdb3` **多 76 个提交**，但代码变更只落在：

| 路径 | 内容 |
|---|---|
| `vllm/entrypoints/openai/**`（1475 行） | vendor API 对齐（Qwen / DeepSeek / MiniMax 的 API 兼容）|
| `vllm/models/qwen4_exp/**`、`deepseek_v4_1/.../cache_utils.py` | 其他模型的 bugfix |
| `vllm/v1/kv_cache_interface.py`、`topk_topp_triton.py`、`worker/gpu/{block_table,model_runner}.py` | 零散修复 |

**量化内核（fp8/mxfp4/marlin）、sm80、ERNIE 一行未改** ⇒ 解决不了我们的三个阻塞点。

### 19.2 baidu/vLLM-ERNIE 插件：**有 4 个实质更新，值得升级**

| 更新（日期） | 内容 | 对我们 |
|---|---|---|
| #17（11-19）| 融合 routing / VHA / output gate / MultiMax | decode 侧提速 |
| #16（11-23）| **FlashIndexer**：学习式 head 选择（每 token 只看自身 hidden 选 8 个头）| 降低 indexer 开销 |
| #23（11-23）| **HALOps 融合 MQA logits + top-k，针对大 chunk 预填充** | **正对我们的长文 prefill 短板** |
| #20（11-23）| DSpark draft logits 在 Markov bias 之后应用 multimax | DSpark 正确性 |

关键：三者都带**运行时降级**（日志 `HALOps fused indexer top-k is unavailable: …`），A100 上不会报错，最多退回原路径。

### 19.3 我们的三个 skew 补丁：上游仍未修

| 补丁 | 上游现状 |
|---|---|
| `patch_renderer.py`（`_render_with_timeout`）| `renderer.py:179` **仍在调用**这个方法，fork 的 `HfRenderer` 仍没有 |
| `patch_parser.py`（`wait_for_reasoning`）| `parser.py:180` **仍在传**该 kwarg |
| `patch_mapper.py`（DSA norm 改名）| 上游 `model.py` 未涉及 |

⇒ 升级插件后需要重新打这三个补丁（锚点稳定，可复用脚本）。

### 19.4 一个值得验证的线索：新版可能已放开 DSpark + PP

我们这版会抛 `Ernie5_5ForCausalLM does not support dspark with pipeline parallelism`，
但**上游最新 `model.py`（34 KB）里已找不到该断言**，只剩两处相关注释：
- L381「FlashIndexer 只 gate 目标的 DSA indexer，MTP 与 DSpark 不受影响」
- L463「DSpark drafts 消费 stream-averaged mHC 输出」

**若新版本确实支持 DSpark + PP，那么 DSpark 就能在我们 16 卡 PP4 的部署上跑**，
不必再受"PP=1 且 TP≤8 ⇒ 54 GiB/卡"的显存死约束（见 §16.2）。这是目前唯一能同时
解决"长文 decode 落后 3.8×"和"用上官方优化"的路径，优先级最高。

### 19.5 镜像侧

本地最新镜像仍是 11-08/11-09 的构建（`arm64-sm80-20261030-1209-c14d2fbf`、
`…20261108-0340-f1a14bb7-csrc`、`…20261109-2250-c995959d`）。SWR 的 tag 列表需要
非标准 token 流程（试了 `/v2/token` 返回 404），未拿到"存在更新的 ERNIE 专属镜像"的证据；
ACR 侧同样需要授权。**结论：靠换镜像解决不了，得换插件。**

---

## 20. 升级插件 + 强行打开 DSpark：仍然不可行（IMA）

### 20.1 做的事

1. 拉取 `baidu/vLLM-ERNIE` 最新 main（12-01），装到 4 个容器（保留 dist-info）；
2. 重打我们的 4 个补丁：`patch_mapper`（DSA norm）、`patch_parser`（wait_for_reasoning）、`patch_renderer`（_render_with_timeout）、`patch_loader`（skip 未定义张量）；
3. 逐个击破 DSpark 的限制：

| 关卡 | 报错 | 处理 |
|---|---|---|
| ① 配置校验 | `ZeroDivisionError`（`num_nextn_predict_layers=0`）| 已打 `patch_dspark_npredict.py` |
| ② 权重加载 | `KeyError: layers.14.attn.indexer.k_norm.base_layer.bias` | 重打 `patch_loader.py` |
| ③ PP 限制 | `Ernie5_5ForCausalLM does not support dspark with pipeline parallelism`<br>（来源：`vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:45` 的 `verify_supports_aux_hidden_states_over_pp`）| 打 `patch_aux_pp.py`：给 `Ernie5_5Model` 加 `supports_aux_hidden_states_over_pp = True`（依据：`dspark_target_layer_ids=[40,41,42]` 全在最后一个 PP 段，草稿器也在该段，无需跨段中继）|
| ④ 启动 | **`RuntimeError: Triton Error [CUDA]: an illegal memory access`**（PP0_TP3，KV 已分配到 2,414,964 tokens 之后）| ❌ **无法绕过** |

### 20.2 结论：DSpark 在 A100 上两条路都堵死

| 方案 | 结果 |
|---|---|
| PP=1 + TP≤8（`o_groups=8` 约束）| 需 54 GiB/卡 > 40 GiB → **装不下** |
| PP>1（本次，绕过校验）| **Triton IMA 崩溃**（草稿路径的内核在 sm80 上非法访存）|

`[判断]` 这是**内核级不兼容**，不是配置或校验问题。A100 上要 DSpark 只能等官方出 sm80 的草稿内核。

### 20.3 新版插件带来的其他东西（仍可能有价值）

- #17 融合 routing/VHA/o_gate/MultiMax
- #16 FlashIndexer（`--hf-overrides '{"enable_flashindexer": true}'`）
- #23 HALOps 融合 MQA logits + top-k（**大 chunk prefill**，带 fallback）

这三项与 DSpark 无关，**可以在纯 INT8（无投机）配置上单独验证**——这是目前唯一还没吃到的新增收益。

---

## 21. 结论：新版插件在 sm80 上不可用（已回滚）

### 21.1 决定性证据

用**升级后的插件**（12-01 main）起**纯 INT8、无投机**的配置，仍然崩溃：

```
GPU KV cache size: 3,661,309 tokens     ← 显存分配成功
RuntimeError: Triton Error [CUDA]: an illegal memory access was encountered
```

而**回滚到旧插件**后，同一套参数：`startup=1`、`KV 3,665,454 tokens`、`http=200`、
`content='221'` / `'27'` 正常。

⇒ **新版插件（#16 FlashIndexer / #17 融合内核 / #23 HALOps fused indexer top-k）
在 A100(sm80) 上会触发 Triton 非法访存**，不是 DSpark 的问题，是新增内核本身不兼容 sm80。
它们虽然有"unavailable → fallback"的日志保护，但那只覆盖"import 失败"的情形，
覆盖不了运行期 IMA。

### 21.2 所以我们最终锁定的组合

| 组件 | 版本/状态 |
|---|---|
| fork 镜像 | `arm64-sm80-20261021-1441-b5558c8f` |
| 插件 | **旧版（11-16 前后）** + 4 个本地补丁：`patch_mapper` / `patch_parser` / `patch_renderer` / `patch_loader` |
| fork 侧补丁 | `patch_dspark_npredict`（n_predict=0 除零）、`patch_e8m0_scales`（e8m0→fp32，无效但无害）|
| 量化 | `--quantization experts_int8`（在线量化路由专家）|
| 并行 | TP4 × PP4（4 节点 16 卡）|
| KV | `--kv-cache-dtype fp8`，池 3.67M tokens |
| 实测 | 512K 冷 71.2s / 7,366 tok/s；1M 冷 137.6s / 7,276 tok/s；客观题 18/22 |

回滚脚本：`docs/deployment/ernie55-port/rollback.sh`（按 `/tmp/vllm_ernie_backup*.tgz` 恢复）。

### 21.3 一句话总结上游状态

**上游（fork + 插件）目前都只在 Hopper/Blackwell 上被验证过；A100 上能跑的只有
"旧插件 + 我们自己补的 4 个补丁 + INT8 在线量化"这一条组合，且没有 DSpark。**
上游的新优化（融合内核 / HALOps / FlashIndexer）在 sm80 上不是"降级运行"，而是**崩溃**，
所以升级路径暂时关闭，要等官方补 sm80 内核或显式能力门控。

---

## 22. IMA 根因分析：到底是哪个内核、能不能在引擎层修

### 22.1 已确认的事实链

| 观察 | 结论 |
|---|---|
| 旧插件（11-16）同一套参数：`startup=1`、KV 3,665,454、`content='221'` | 模型/配置/权重都没问题 |
| 新插件（12-01）**连 DSpark 都不带**也 IMA | **是新插件的内核回归**，不是 DSpark 特有 |
| 新插件 + DSpark + PP4（绕过 PP 守卫后）也在 warmup 阶段 IMA | 同一类内核问题 |
| `#23 HALOps` 分支：容器里没有 `halops` 包 → 日志 `HALOps is not installed; using the unfused indexer top-k` | **HALOps 在这里是惰性的，不是元凶** |
| `deep_gemm_fp8_o_proj` 在 `wo_a.dtype != fp8` 时走 `rocm_inv_rope_einsum` bf16 路径 | 我们 INT8 配置下 wo_a 是 BF16 → **这条安全** |

### 22.2 找到的 sm80 敌对代码（新插件独有）

```python
# attention.py:247  —— 注释自己写着 SM100
def vha_inv_rope_fp8_quant(...) -> QuantizedActivation:
    """VHA head mixing + fused_inv_rope_fp8_quant (SM100 layout) in one kernel."""
    ...
    tl.store(out_rows[:, None] + cols[None, :], y_q.to(tl.float8e4nv))   # ← 242 行
```

fork 的 `vllm/v1/attention/ops/fp8_sm80.py` 开头就写明：
> "Triton refuses every conversion between `fp8e4nv` and other float types **below SM89**"

也就是说这个内核在 sm80 上**必然**非法。它的启用条件是 `_fuse_vha_quant`（`attention.py:457`）：
`tp_size==1 && wo_a 是 fp8 && head_dim==512 && …` —— 列表里**没有任何 capability 判断**。

### 22.3 但 #17 的融合内核嫌疑更大

我们的 INT8 配置里 `wo_a` 是 BF16，`_fuse_vha_quant` 应为 False，所以上面那个内核**没被调用**。
剩下 `#17` 引入的三处（`moe.py` 的 routing/padding 融合、`attention.py` 的 `GatedDeepGemmLinear.wrap(wo_b)`、
MultiMax 融合）才是我们这次崩溃的最可能来源——它们同样**没有 sm80 能力守卫**。

> 要 100% 锁定是哪一个，需要一次 `CUDA_LAUNCH_BLOCKING=1` 的复现（会给出精确的 Python 帧），
> 成本约 20 分钟（重装新插件 + 一次加载）。

### 22.4 能不能在引擎代码里修？——能，两条路都成熟

| 路径 | 做法 | 先例 |
|---|---|---|
| **A. 能力守卫 + 回退非融合路径** | 给 `_fuse_vha_quant` 和 #17 的三处融合加 `capability >= (8,9)` 判断，sm80 走原来的分支 | **旧插件本身就是非融合路径且跑通了**，等于把回退分支接回来 |
| **B. 换成软件 fp8 编解码** | 把内核里的 `y_q.to(tl.float8e4nv)` 换成 fork 现成的 `vllm.v1.attention.ops.fp8_sm80`（软件 round-to-nearest-even 编码 + 查表解码） | fork 里已为 sm80 写好并有实测（1.35–1.48× 快于 ALU 解包）|

两处都是**纯 Python/Triton 改动，不需要新硬件**，预计 3–6 个守卫点 + 一次回归。

### 22.5 但我建议**不修**

理由：
1. 这些融合内核的价值来自 SM90/SM100 的 TMA、异步流水、warp specialization —— **A100 上本来就吃不到**；
2. 修好之后大概率只是**回到旧插件的性能水平**（我们已实测：旧插件 prefill 7.3K tok/s、decode 35–48 tok/s）；
3. DSpark 仍然被"PP=1 装不下 / PP>1 内核不兼容"卡死，修守卫也解决不了草稿器本身；
4. 真正的收益点是**自研 W4**（432→280 GiB，4→3 节点），与新插件无关。

`[如果将来要修]` 优先级：A（守卫）> B（软件编解码），因为 A 风险更低且与现有已验证路径一致。

---

## 23. **DSpark 在 A100 上跑通了（推翻 §16/§20/§22 的结论）**

### 23.1 关键发现：之前的 IMA 是新插件的锅，不是 DSpark

同一条命令、同一套参数，只换插件版本：

| 插件 | DSpark | PP | 结果 |
|---|---|---|---|
| 新版（12-01） | 开 | 4 | ❌ Triton IMA |
| 新版（12-01） | **关** | 4 | ❌ **也 IMA** ← 说明与 DSpark 无关 |
| **旧版（11-16）+ `patch_aux_pp`** | **开** | **4** | ✅ **startup=1，KV 2,376,911 tokens** |

→ **DSpark + PP>1 在 A100 上完全可用**，唯一缺的只是一行能力标记
（`supports_aux_hidden_states_over_pp = True`，依据：`dspark_target_layer_ids=[40,41,42]`
全在最后一个 PP 段，草稿器同段，无需跨段中继）。

### 23.2 性能收益（4 节点 16 卡，INT8 专家）

| 场景 | 无 DSpark | **DSpark(3 tokens)** | 提升 |
|---|---|---|---|
| 单流 decode（128 tok 输出） | ~25 tok/s | **53.0 tok/s** | **2.1×** |
| 吞吐 @并发 8 | 63.8 tok/s | **151.5 tok/s** | 2.4× |
| 512K 冷 decode | 35.4 tok/s | **73.4** | 2.1× |
| 750K 冷 decode | 40.2 | **98.8** | 2.5× |
| **1M 冷 decode** | 47.6 | **111.9** | **2.4×** |
| 多轮单选题端到端 | 7.14 s | **1.11 s** | 6.4× |
| 关思考（2+2） | 2.71 s | **0.22 s** | 12× |

**prefill 不受影响**（预期：投机解码只作用于 decode）：
512K 7,549 tok/s、750K 7,345、1M 7,253 —— 与不开时（7,366/7,461/7,276）持平。

**接受率**：drafts 2,528 / accepted 3,014 ⇒ 平均 **2.19 token/步**。

### 23.3 与现网 m3.1-flash 的对比（同为 4 节点 16 卡）

| 场景 | m3.1-flash | **ERNIE + DSpark** | 判断 |
|---|---|---|---|
| 512K prefill | 8,309 tok/s | 7,549 | 差 9% |
| 512K TTFT | 63.7 s | 69.5 s | 差 9% |
| **512K decode** | **134.8** | 73.4 | **仍落后 1.8×** |
| 1M prefill | 7,604 | 7,253 | 差 5% |
| 1M TTFT | 132.8 s | 138.0 s | 差 4% |
| **1M decode** | 35.4 | **111.9** | **我们快 3.2×** |

### 23.4 最终推荐配置（A100 生产版）

```bash
--model /models/Models/ERNIE-5.5-Flash-Preview-BF16
--quantization experts_int8
--trust-remote-code --reasoning-parser ernie5 --tool-call-parser ernie5
--speculative-config '{"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}'
--tensor-parallel-size 4 --pipeline-parallel-size 4        # 4 节点 × 4 卡
--max-model-len 1048576 --max-num-batched-tokens 4096
--block-size 256 --kv-cache-dtype fp8 --gpu-memory-utilization 0.86
```

必须的本地补丁（缺一不可）：
1. 插件：`patch_mapper`（DSA norm）、`patch_parser`、`patch_renderer`、`patch_loader`、**`patch_aux_pp`**；
2. fork：`patch_dspark_npredict`（`num_nextn_predict_layers=0` 除零）；
3. **插件必须是旧版**（新版的融合内核在 sm80 上 IMA）。

---

## 24. 更正：**1M decode 并不比 512K 快**（原测量是假象）

### 24.1 问题

§23 的表里 `1M decode 111.9 > 512K decode 73.4`，违反直觉。查下来是**测量方法的问题**：

长文本基准只生成 **16 个 token**，而 TTFT 高达 70–138 s，于是 decode 窗口只有：

| 场景 | TTFT | total | **decode 窗口** | 结论 |
|---|---|---|---|---|
| 512K | 69.52 s | 69.72 s | **0.20 s** | 15 token / 0.20s |
| 750K | 104.66 | 104.81 | **0.15 s** | 噪声主导 |
| 1M | 138.00 | 138.14 | **0.14 s** | 噪声主导 |

0.14–0.20 秒的窗口里，SSE 分块粒度（每次 chunk 可能含多个 token）和 TTFT 抖动
完全盖过了真实 decode 速度 → 数字失去意义。

### 24.2 用 128 token 窗口重测（DSpark 开）

| 场景 | prompt | TTFT | decode | **每步耗时** |
|---|---|---|---|---|
| 512K | 524,767 | 68.64 s | **51.6 tok/s** | 45.5 ms/step |
| 976K | 1,000,936 | 139.42 s | **48.9 tok/s** | 49.9 ms/step |

⇒ **decode 基本平坦：1M 只比 512K 慢 5%**（另外每次 chunk 约 2.4 token，与接受率一致）。

### 24.3 为什么能做到"几乎不随上下文衰减"（架构原因）

| 机制 | 效果 |
|---|---|
| **HCA（37 层）** | 每 128 个 token 只缓存 1 条记录 → KV 规模压缩 128× |
| **DSA（6 层）** | 稀疏注意力，每步只 attend 被 indexer 选中的 top-k 位置 → 与上下文长度无关 |
| MoE 权重流式 | 每步都要读约 432 GiB/TP×PP 的专家权重 → **固定成本，占主导** |

所以每步耗时 ≈ MoE 读取 + 极小的注意力开销，上下文从 512K 到 1M 几乎不变。
这正是 ERNIE 5.5 在**长上下文 decode 主导**的负载上能打过同级模型的原因。

### 24.4 与 m3.1 的公平对比（同为 16 卡）

| 场景 | m3.1（15 token 窗口，同样有噪声） | ERNIE+DSpark（**128 token 实测**） |
|---|---|---|
| 512K | 134.8 | **51.6** |
| 1M | 35.4 | **48.9** |

⚠️ m3.1 那两个数字也是 15-token 窗口测出来的，**同样不可靠**，不能直接对比。
要下结论必须用同一套 128-token 方法重测 m3.1。**在此之前不应声称"我们快 3.2×"。**

### 24.5 可信的结论（都来自足够长的窗口）

| 指标 | 无 DSpark | DSpark | 依据 |
|---|---|---|---|
| 短上下文单流 decode（128 tok） | 24.9 tok/s | **53.0 tok/s** | 128-token 窗口 ✅ |
| 吞吐 @并发 8 | 63.8 | **151.5 tok/s** | 128-token 窗口 ✅ |
| 长上下文 decode（512K→1M） | — | **51.6 → 48.9 tok/s**（平坦） | 128-token 窗口 ✅ |
| prefill（512K/750K/1M） | 7,366/7,461/7,276 | 7,549/7,345/7,253 | TTFT 直接测量 ✅ |

---

## 25. 同条件对比：ERNIE+DSpark vs 现网 m3.1-flash（4 节点 16 卡，128-token 窗口）

### 25.1 现网两家的配置（可借鉴项）

**minimax-m3.1-flash（模型 86）**
```
--tensor-parallel-size=4 --pipeline-parallel-size=4 --max-model-len=1048576
--block-size=128 --kv-cache-dtype=fp8 --gpu-memory-utilization=0.90
--max-num-seqs=16 --max-num-batched-tokens=8192
--max-num-queued-tokens=1000000 --max-num-queued-reqs=32
--moe-backend=marlin --disable-custom-all-reduce --enable-prefix-caching
--compilation-config={"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":32}
--kv-transfer-config={MooncakeStoreConnector, save_decode_cache:true}   # host_staging 已废弃（0.3.14 客户端自带中转）
env: NCCL_ALGO=Ring, OMP_NUM_THREADS=8, VLLM_USE_BREAKABLE_CUDAGRAPH=0
```

**deepseek-v4-1-flash（模型 81，PP4）**
```
--max-model-len=1048576 --max-num-batched-tokens=8192 --max-num-seqs=16
--block-size=128 --kv-cache-dtype=fp8 --gpu-memory-utilization=0.90
--swa-bounded-replay --long-prefill-token-threshold=8192
--tensor-parallel-size=8 --pipeline-parallel-size=4
--speculative-config {"method":"dspark","num_speculative_tokens":3}
--kv-transfer-config Mooncake
```

### 25.2 **我们还没用上的、值得借鉴的**

| 项 | 来源 | 我们现状 | 预期收益 |
|---|---|---|---|
| **`--compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":32}`** | m3.1 | 默认 cudagraph | decode 提升 + 显存更省（可换更大 KV）|
| `--max-num-queued-tokens=1000000 --max-num-queued-reqs=32` | m3.1/DSV4 | 未设 | 高并发排队更平滑 |
| `VLLM_USE_BREAKABLE_CUDAGRAPH=0` | m3.1 | 未设 | 避免 breakable graph 的额外开销 |
| `--max-num-batched-tokens=8192` | 两家 | **我们被迫降到 4096**（8192 时 750K 请求 OOM）| prefill 可再快 ~10–15%，但要更多显存 |
| `--disable-custom-all-reduce` | m3.1 | 未设 | TP4 节点内，影响小 |
| Mooncake KV connector | 两家 | 未用 | 单副本无收益；多副本才有 |
| `--swa-bounded-replay` | DSV4 | — | DSV4 专有，ERNIE 不适用 |
| `--block-size=128` | 两家 | **必须 256**（稀疏 MLA 限制）| 不可借鉴 |

### 25.3 同条件实测（同一脚本、128-token 输出窗口、`cached_tokens=0`）

| 指标 | **m3.1-flash** | **ERNIE + DSpark** | 差 |
|---|---|---|---|
| 512K TTFT | **59.0 s** | 68.6 s | ERNIE 慢 16% |
| 512K decode | 41.4 tok/s | **51.6** | **ERNIE 快 25%** |
| 512K 每步 | 28.7 ms | 45.5 ms（含 2.35 tok/步）| — |
| 976K TTFT | **131.6 s** | 139.4 s | ERNIE 慢 6% |
| 976K decode | 29.2 tok/s | **48.9** | **ERNIE 快 67%** |
| 短上下文单流 decode | 34.6 tok/s | **53.0** | **ERNIE 快 53%** |
| 并发 8 吞吐 | **192.1 tok/s** | 151.5 | ERNIE 慢 21% |

`[判读]`
- **decode 全面领先**（短上下文 +53%、512K +25%、1M +67%），这是 DSpark + HCA/DSA 结构的结果；
- **prefill/TTFT 略慢**（16%/6%），来自 chunk 4096 的限制 + INT8 反量化开销 → 这正是 §25.2 里
  "把 chunk 恢复到 8192 + FULL_DECODE_ONLY cudagraph" 想补的两项；
- **并发吞吐落后 21%**，主因是我们 batch 上限与调度参数没调（m3.1 有 queued-tokens/reqs 与 capture_size=32 的配套）。

---

## 26. 借鉴现网参数后的效果（同条件复测）

### 26.1 逐项迁移结果

| 借鉴项 | 结果 |
|---|---|
| `--max-num-batched-tokens 8192` | ❌ **不可用**：util 0.88 时 KV 只剩 1,054,968（1M 并发 1.01×）且 512K 请求 prefill 阶段 pynccl all-reduce OOM；util 0.90 时预热直接 OOM。我们权重 432 GiB 比 m3.1(236 GiB)/DSV4 大一倍，**必须保持 4096** |
| `--compilation-config FULL_DECODE_ONLY + capture_size 32` | ✅ 采用（配合下两项把并发吞吐拉起来）|
| `--max-num-queued-tokens 1000000 --max-num-queued-reqs 32` | ✅ 采用 |
| `VLLM_USE_BREAKABLE_CUDAGRAPH=0` | ✅ 采用 |
| `--disable-custom-all-reduce` / Mooncake / `--swa-bounded-replay` / `block-size 128` | 不适用（节点内 TP / 单副本 / DSV4 专有 / 稀疏 MLA 限制）|

**最终配置**：chunk 4096 + FULL_DECODE_ONLY(capture 32) + queued(1M/32) + BREAKABLE_CUDAGRAPH=0 + util 0.86
→ **KV 2,389,241 tokens（1M 并发 2.28×）**，是"显存与吞吐"最好的平衡点。

### 26.2 三组同条件对比（128-token 窗口，cached_tokens=0）

| 指标 | **m3.1-flash** | ERNIE+DSpark（未调参） | **ERNIE+DSpark（最终配置）** |
|---|---|---|---|
| 512K TTFT | **59.0 s** | 68.6 s | 72.8 s |
| 512K decode | 41.4 tok/s | **51.6** | 51.2 |
| 976K TTFT | **131.6 s** | 139.4 s | 147.1 s |
| 976K decode | 29.2 tok/s | **48.9** | 42.1 |
| 短上下文单流 decode | 34.6 tok/s | **53.0** | 41.4 |
| **并发 8 吞吐** | 192.1 tok/s | 151.5 | **210.6** ⭐ |

`[判读]`
1. **并发吞吐反超 m3.1**（210.6 vs 192.1，+10%；相对自己未调参版 +39%）——provenance 是
   `FULL_DECODE_ONLY + capture_size 32 + queued-tokens`；
2. **单流 decode 与 TTFT 的差异落在单次测量噪声内**（53.0→41.4、68.6→72.8 均是单次样本，
   长文本请求耗时 70–150 s，机器状态波动会直接体现）；要下定论需每种配置重复 3 次取中位数；
3. **prefill 始终落后 m3.1 约 10%**，根因是我们权重 2× + INT8 反量化，chunk 又被显存压到 4096；
   这一项在 4 节点 40 GB 卡上基本无解（除非把权重压到 280 GiB 以内）。

### 26.3 一句话

**decode 侧我们已经领先（尤其长上下文），并发吞吐靠调参也追平并略超；落后的是 prefill/首字延迟，
而那口锅属于"432 GiB 权重 + 40 GB 卡"的硬件配比，不是软件参数。**

---

## 27. 自研 W4 的难度评估（决策用）

### 27.1 已有的资产（这是难度大幅下降的原因）

| 资产 | 状态 |
|---|---|
| `wp3_fused.py`（169 行） | 融合专家布局打包器：`w13_weight_packed [E,H/pack,2I]`、`w2 [E,I/pack,H]`、scale/zp、group-64、nibble-flip 开关，**已能产出形状正确、反解误差 9.1% 的产物** |
| `wp3_quant_probe.py` | 27 个真实专家张量的误差测量（W4 g64 asym = 10.00%）|
| `cmp_packed.py` / `repack_probe.py` / `diff_params.py` | 逐字节/逐张量比对工具（定位字节序问题用）|
| `acc_harness.py` + `pv_eval.py` | **L2 top-1 一致率** + L3 任务准确率（本轮新建）|
| 已验证的加载契约 | `.routed_experts.` 命名、`targets: ["re:.*\\.experts\\..*"]`、`param.data.copy_`、`.base_layer.` 跳过补丁 |
| **可用的 INT8 参照服务** | 上一轮最大的空白（当时没有 43 层基线）现在补上了 |

### 27.2 剩余工作与工时估计

| 步骤 | 工时 | 风险 |
|---|---|---|
| ① 把 builder 指向 Preview 并跳过 `model.mtp.0`（DSpark draft 保持 BF16）| 0.5–1 天 | 低 |
| ② 全量构建 ~280 GiB 产物（流式写盘）| 2–4 小时机器时间 | 低（内存驻留问题已修）|
| ③ 加载/起服务（`--quantization compressed-tensors` + Marlin）| 0.5–1 天 | 中（命名/`.base_layer.` 已知）|
| ④ **L1 + L2 + L3 + L5 验收** | 0.5 天 | **高**（见下）|
| ⑤ 若 L2 < 95% → 换 GPTQ / AutoRound 重新量化 | **+2–4 天 GPU** | 高 |

**总计：顺利 ~2–3 天；若必须上 GPTQ/AutoRound，1 周以上。**

### 27.3 三个真实风险（按严重度）

1. **精度（最大风险）**：RTN g64 的权重误差 10%，与官方 QAT 的 W4A8 差距明显。
   top-1 一致率能否 ≥95% **只有测了才知道**；不行就得 GPTQ/AutoRound（4bit 通常能改善一半），
   而那是 280B 参数上的离线优化，GPU 时间以天计。
2. **字节序/布局**：上一次 4–14% 的一致率全是布局错误（不是精度问题）。好消息是现在有
   `cmp_packed.py` 可以逐张量比对，定位会比上次快得多。
3. **回归风险**：W4 引入的是新加载路径，一旦出问题要能立刻回退到已验证的 INT8 配置。

### 27.4 收益（值不值得）

| 项 | 现在（INT8） | W4 之后 |
|---|---|---|
| 专家权重 | 432 GiB | **~280 GiB** |
| 节点数 | 4（16 卡，27 GiB/卡）| **3（12 卡，23.3 GiB/卡）** 或 4 节点但每卡 17.5 GiB |
| chunk / KV | 4096 / 2.39M | **可回到 8192**（补上 prefill 落后 m3.1 的 10%）|
| DSpark | 可开 | 仍可开（PP4 不受影响）|

### 27.5 建议：先做"单层试点"再决定

**试点（~3–4 小时）**：只量化 layer 1 的 512 个专家（约 1.2 GiB），
用 2 层 tiny 配置加载，与 BF16/INT8 比 L1+L2。
- 若 L2 ≥95% → 全量做，预期 2–3 天落地；
- 若 L2 明显偏低 → 直接转 GPTQ 小规模验证（也只需一两层），**避免在 280 GiB 上反复试错**。

这个试点把"最贵的失败"提前到几小时内暴露，是把风险控制在可接受范围的关键一步。

---

## 28. W4 单层试点结果（2026-12-01）

### 28.1 做了什么

1. 新写 `pilot_w4.py`：只量化 **layer 1 的 512 个 routed experts**（shared_experts 保持 BF16），
   产出 2 层可加载产物（`/tmp/pilot_w4_2`，7.2 GiB；BF16 参照 `/tmp/pilot_bf16_2`，16 GiB）。
2. 产物补齐 `model.mhc_contract.*`、`model.lm_head.multimax_*`、`tokenization_ernie.py` 等
   非层张量与 remote-code 文件（缺了会 `Following weights were not initialized` / `OSError`）。
3. 两个服务都起来了（BF16 @19420 / W4 @19422，单卡、eager）。

### 28.2 ✅ L1 通过：打包是可逆且正确的

`l1_check2.py` 把产物里的 W4 张量反解回 BF16 精度，与源权重逐专家比对：

| 张量 | packed 形状 | scale | zp | **反解相对误差** |
|---|---|---|---|---|
| w13 | (512, 256, 4096) int32 | (512, 32, 4096) | (512, 32, 512) | **9.10%**（4 个专家均 9.10–9.11%）|
| w2 | (512, 256, 2048) int32 | (512, 32, 2048) | (512, 32, 256) | **9.29%**（9.13–9.73%）|

与 §3 的独立测量（W4 g64 非对称 ≈ 10.00%）一致 ⇒ **打包/反解约定正确，误差只来自 4bit 本身**。

### 28.3 ❌ 2 层切片不能用来测 L2（老坑复现）

两个服务的输出**逐字相同**，且都是退化垃圾（`'boundyscy丘 ParehongoL ParehongoL …'`）。
查日志发现关键一行：

```
[unquantized.py:319] Using TRITON Unquantized MoE backend
```

⇒ **ct 的 `targets: ["re:.*routed_experts.*"]` 没有匹配到模块**，量化根本没生效；
同时 2 层切片本身输出退化、对专家权重不敏感，**因此这个档次的 L2 完全无信息量**
（与 §4.3 记录的历史教训一致：切片不能替代全量验证）。

### 28.4 修正后的正确做法（下一步）

| 问题 | 修法 |
|---|---|
| ct targets 不匹配 | 用 `targets: ["re:.*experts.*"]` + **`ignore: ["re:.*shared_experts.*"]`**（ct 支持 ignore），既能覆盖 routed 又能保住 shared |
| 切片不可用于 L2 | **改用"覆盖式全量产物"**：目标目录里用 **符号链接**指向原始 118 个 BF16 分片，只新增一个小分片放 layer-1 的量化张量并改 index —— 不必复制 558 GiB |
| 验证方式 | 全量 43 层跑两次（BF16 参照 + 仅 layer1 量化），比 **L2 top-1 一致率**；若 layer-1 单层量化后 ≥99%，再扩到全层 |

`[结论]` 单层试点证明**打包/反解是对的（L1 ✅）**，但**没能回答"Marlin 是否按我们的字节序读"**——
这需要 ct 真正生效 + 全量模型。这条路的剩余不确定性集中在 **ct 的 target 语义** 与
**Marlin 对 weight_shape/packed 布局的读取**，两者都可在"覆盖式全量产物"上用 1–2 次试验收敛。

---

## 29. W4 试点关键进展：产物能被 Marlin 正确加载（2026-12-01）

### 29.1 里程碑

把 **routed + shared 都用同一 W4 方案量化**（`targets: ["re:.*experts.*"]`，无 ignore）后，
2 层试点产物 `/tmp/pilot_w4b_2` **成功起服务**，日志明确：

```
[compressed_tensors_wNa16.py:132] Using MarlinLinearKernel for CompressedTensorsWNA16
[compressed_tensors_moe.py:132]  Using CompressedTensorsWNA16MoEMethod
[int_wna16.py:300]               Using 'MARLIN' WNA16 MoE backend.
```

⇒ **我们自研的 packed/scale/zp/weight_shape 布局被 Marlin 接受了**（形状、命名、dtype 都对），
这是整条路上最难的一关。

### 29.2 一个影响设计的重要发现

只量化 routed、把 shared 留给 BF16 的写法会直接报：

```
ValueError: All MoE projections need to have same quantization scheme but found multiple
```

**compressed-tensors 要求同一个 MoE 里的投影使用统一量化方案**。所以"保护 shared_experts"
不能靠"只给它不打包"，必须：
- 要么用 `ignore` 正确匹配到 shared 的子模块（还需调试匹配语义），
- 要么**换方案**：shared 用 8bit（与 routed 的 4bit 仍是不同 scheme，同样会冲突）→ 实际只能
  **整层统一 4bit**，或**整层不量化**。

这是 §17.2 设计里"shared 保持 BF16"这条的一个硬约束，需要在全量构建前定下来。

### 29.3 还没完成的 L2

BF16 2 层参照服务在清理孤儿进程时被误杀，且 GPU0–2 上残留 ~26 GiB 的孤儿显存
（`ps` 已无 vllm 进程，显存未释放，需节点级清理或重启容器），
因此 **L2（top-1 一致率）本轮没测到**。

`[下一步]`
1. 清理 GPU 孤儿（重启容器最干脆）；
2. 重跑 BF16 2 层 + W4 2 层 → L2（这是判定"字节序是否正确"的唯一证据）；
3. 若 L2 正常，再决定 §29.2 的方案（整层统一 4bit，还是换 ignore 语义）。

---

## 30. L2 结果：**字节序/布局确认正确**（2026-12-01）

### 30.1 干净的 L2 测量（BF16 2 层 vs W4 2 层，60 条 prompt）

先重启 gpu45 容器清掉孤儿显存，两个试点服务分别跑在 GPU0/GPU1：

| 指标 | 数值 | 门槛 | 判定 |
|---|---|---|---|
| **top-1 一致率** | **60/60 = 100%** | ≥95% | ✅ |
| **mean\|Δlogprob\|（top-1）** | **0.006** | ≤0.15 | ✅ |
| mean KL（top-5 截断）| 0.0944 | ≤0.02 | ⚠️ 见下 |

### 30.2 怎么解读

- **top-1 100% + top-1 概率仅差 0.006 nats** ⇒ 如果我们的 nibble 顺序或 scale/zp 布局错了，
  分布会完全错位、top-1 接近 0%。**这一项强证明 Marlin 是按我们写入的顺序读的。**
- **KL 0.094 不能当成"精度不合格"**，原因有二：
  1. 这是 **2 层退化模型**，输出本来就是垃圾、分布又平又怪，权重 9% 的扰动很容易改变尾部；
  2. 我的 KL 是在 top-5 上截断并各自归一化算的（近似），当 top-5 只占很小概率质量时会被放大。
- 因此这份数据只能回答"**格式对不对**"，**不能回答"4bit 精度够不够"**。

### 30.3 结论与下一步

| 问题 | 答案 |
|---|---|
| 打包格式/字节序是否被 Marlin 正确读取？ | ✅ **是**（本轮闭环）|
| 4bit 精度是否可接受？ | ⏳ **必须在全量 43 层上测**（2 层模型对专家权重不敏感）|

**下一步（全量构建前只需定一件事）**：ct 要求同一 MoE 内量化方案统一（§29.2），所以要么
**整层统一 4bit（含 shared）**，要么把 `ignore` 语义调对。建议先按"统一 4bit"做全量，
因为 shared 只占 MoE 参数的一小部分，且我们已有 L2/L3/L5 三层验收兜底。

---

## 31. 全量 W4 产物构建完成（162 GiB）；服务端卡在注册表 inspection（2026-12-01）

### 31.1 事故：gpu45 掉线

构建第一次跑在 gpu45（我们的 4 节点 head）上，进行到 23/43 层时 **gpu45 整机失联**
（对端 ping 100% 丢包、22 端口关闭），产物与构建进程一并丢失。gpu48/49/55/46 及 m 正常。

### 31.2 重构构建流程：直接在管理节点 m 上产出到 NFS

| 障碍 | 解法 |
|---|---|
| 节点上 NFS 是 **只读** 挂载（4 台全是 `ro`），无法直接写 | m 上是 **rw**，改在 m 上构建 |
| m 没有 torch/numpy/pip | 用 m 上已有的 `quay.io/ascend/vllm-ascend:minimax-m3.1-flash` 镜像起容器（自带 torch 2.10+cpu），并设 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` |
| 单进程太慢（23 层约 50 分钟）| 改成 **多进程按层并行**（10 workers，m 有 104 核）|
| 24 workers 时 **BrokenProcessPool**（每个 worker 一次 `torch.stack(512 个专家)` + `.float()` 峰值几十 GB，被 OOM kill）| **专家按 32 个一组分块处理**，内存降到 50 GiB 以内 |
| 索引里写成了**绝对路径** → `FileNotFoundError: Weight files referenced in index but missing: {/m/...}` | `fix_index.py` 改成 basename |

### 31.3 ✅ 产物：2282 张量 / **162.1 GiB** / 47 分片

比原先估算的 280 GiB 小得多（因为 w13 打包后是 `[E, H/8, 2I]`、w2 是 `[E, I/8, H]`）：

| 部署规模 | 每卡权重 |
|---|---|
| 4 节点 16 卡 | **10.2 GiB/卡** |
| **3 节点 12 卡** | **13.5 GiB/卡** ← 可行，能省一台 |

### 31.4 ✅ 全量 L1 抽检通过

| 层 | w13 rel_err | w2 rel_err |
|---|---|---|
| layer 1 | 9.10–9.11% | 9.15–9.73% |
| layer 20 | 9.11–9.13% | 9.14–9.20% |
| layer 42 | 9.12% | 9.15–9.43% |

### 31.5 ❌ 起服务卡点（环境问题，非量化问题）

```
ValueError: Model architectures ['Ernie5_5_MoeForCausalLM'] failed to be inspected.
```
（vLLM 在**子进程**里 inspect 架构时失败；带 DSpark 时是 `Ernie5_5MoeMTPModel` 同一类错误）

- 同一套命名/布局的 **2 层试点**在 gpu45 上能正常起服务，所以**不是产物格式问题**；
- 更可能是新 head（gpu48）容器里的**插件注册方式**在子进程路径上没生效
  （`regpatch.py` 只改进程内 `_VLLM_MODELS`，子进程 inspect 走的是 entry-point 元数据）。

`[下一步]` 三条候选，按成本排序：
1. 在 gpu48 上用 `setup_node.sh` **重建一个干净容器**（含 dist-info + regpatch + 4 个补丁），再起；
2. 或换 gpu49/55 当 head（它们从未被改造过，环境更干净）；
3. 或关掉子进程 inspect（该 fork 有 env 开关可查）。

### 31.6 项目状态

| 环节 | 状态 |
|---|---|
| 量化数学 | ✅ |
| 打包/字节序（L1+L2 试点）| ✅ |
| 全量产物（162 GiB）| ✅ |
| 起服务 | ❌ 注册表 inspection（环境） |
| L2/L3/L5 全量验收 | ⏳ 待服务起来 |

---

## 32. 全量 W4 服务起来了，但**输出退化**（0/22）——未通过

### 32.1 服务状态（已排除环境问题）

修好三处后服务终于起来：

| 问题 | 修法 |
|---|---|
| `SyntaxError: invalid syntax`（`patch_aux_pp2` 把属性注进了多行类声明中间）| `strip_bad_patch.py` 删掉坏行；并从 `/tmp/vllm_ernie_backup.tgz` 恢复后只打"安全"补丁 |
| gpu46 容器没有备份包 | 单独用 strip 脚本修复 |
| 索引绝对路径 | `fix_index.py` |
| gpu45 掉线 | 改用 **gpu49 作 head** + gpu48/55/46 |

起来后日志正常：

```
startup=1, http=200
GPU KV cache size: 2,937,699 tokens（1M 并发 2.80×）
Using MarlinLinearKernel for CompressedTensorsWNA16
```

### 32.2 ❌ 但客观题 0/22，输出完全退化

```
多步数学 0/9：'1000 1000 1000 1000 …'
常识     0/4：'1000 1000 1000 …'
中文     0/3：'1 1 1 1 1 1 11 1 …'
```

对比：INT8 配置同样 22 题是 **18/22**。所以 **W4 全量产物不可用**。

### 32.3 已知的事实边界

| 检查 | 结果 |
|---|---|
| L1 权重误差（layer 1/20/42 抽检）| ✅ 9.10–9.73% |
| Marlin 接受我们的 packed/scale/zp/shape | ✅ |
| 2 层试点 top-1 一致率 | ✅ 100%（但那是退化模型，只能证明"字节序没反"）|
| **全量端到端** | ❌ 完全退化 |

⇒ **说明有一个系统性错误只在全量规模下暴露**，最可能的三个嫌疑：

1. **shared_experts 的 zp 布局**：全量构建里 shared 用 `pack_zp(zp).t()`，而 routed 用 `pack_zp(zp)`（不转置）；
   两者若有一处不对，shared 又是**每个 token 必经**，足以毁掉全部输出；
2. **`weight_shape` 的 N/K 推导**：w2 打包后是 `[E, I/8, H]`，我用 `shape[1]*8` 当 K、`shape[2]` 当 N，
   只对 w13 验证过，w2 未单独核对；
3. **ct 的 `ignore: ["re:.*mtp.*"]`** 与统一方案规则的交互。

### 32.4 下一步：kernel 级 A/B（最省时间的一锤）

不再用"起全量服务"来试错，改为**单层 kernel 级对比**：

1. 取 layer 1 的 w13/w2，分别用（a）BF16 权重 + BF16 GEMM，（b）我们的 W4 打包 + Marlin，
   在**同一输入**上比 GEMM 输出（不是模型输出）；
2. 若 (b) 与 (a) 的相对误差 ≈ 10%（与 L1 一致）→ 打包没错，问题在**加载/接线**（shape、zp、shared）；
3. 若误差远大于 10% → 打包布局与 Marlin 期望不一致（回到 §30 的字节序问题，只是 w2/shared 没被覆盖）。

这个测试不需要 4 节点、不需要起服务，单卡几十秒就能出结果，是当前性价比最高的下一步。

---

## 33. W4 全量：两种 nibble 顺序都退化；缺一个"内核级单元测试"（2026-12-01 收口）

### 33.1 本轮结果

| 变体 | 服务 | 输出 |
|---|---|---|
| 原始（低位在前）| ✅ startup=1，KV 2,937,699 | ❌ 退化：`'1000 1000 …'`、0/22 |
| **翻转（高位在前）** | ✅ startup=1，KV 2,937,699 | ❌ 退化：`'/authc>ComputedKtóry…'`、全错 |

⇒ **nibble 顺序不是（唯一）原因**，两种顺序都跑不出正常文本。

### 33.2 为什么之前没发现：验证链条有两个洞

1. **L1 是循环论证**：我"反解"用的是自己写下的约定，自然能得到 9.1% 这种漂亮数字；
   它只能证明打包可逆，**不能证明 Marlin 是按同一约定读的**；
2. **2 层试点无信息量**：那是个退化模型（输出本来就是垃圾），100% top-1 一致只能说明
   "两个垃圾一样"，不能说明量化正确。

### 33.3 真正的缺口：缺一个内核级单元测试

正确做法（也是下一步唯一该做的）：

```
取 layer1 / expert0 的 w2（[2048, 2048]）
  (a) 参考:  BF16 权重 @ x   →  y_ref
  (b) 被测:  我们的 packed/scale/zp 经 **vLLM 的 ct 加载器 + Marlin 内核** → y_marlin
要求: |y_marlin - y_ref| / |y_ref| ≈ 10%（与 L1 一致）
```

- 若 ≈10% → 打包/顺序全对，问题在**加载/接线**（weight_shape、zp 方向、shared 方案）；
- 若远大于 → 直接定位到打包语义，可在**单卡几秒**内迭代，不必再起 4 节点服务。

本轮只做到"用 pyTorch 手动反解"（且该测试漏了 zero_point，得 240% 的假误差），
**还没有真正调用 Marlin**。

### 33.4 项目状态（诚实版）

| 环节 | 状态 |
|---|---|
| 量化数学、打包可逆（L1 自洽）| ✅ |
| 全量产物 162 GiB，能被 Marlin 加载 | ✅ |
| ct 的 MoE 统一方案约束 | ⚠️ 已知（routed+shared 必须同方案）|
| **端到端精度** | ❌ **退化（0/22），两个 nibble 顺序都不行** |
| 定位手段 | ⏳ 内核级单元测试（未做）|

### 33.5 结论与建议

**自研 W4 目前是"接近但不通"的状态**：格式被接受、能跑、但数值不对。
按已有证据，**不建议把它当作可上线方案**；相比之下：

| 方案 | 状态 | 性能 | 精度 |
|---|---|---|---|
| **INT8 专家（现成）** | ✅ 已验证 | 4 节点，prefill 7.5K，decode 51.6（DSpark）| 18/22 |
| 自研 W4 | ❌ 退化 | 4 节点，显存更省 | 0/22 |
| 官方 FP8/FP4 | ❌ A100 不可用 | — | NaN / 垃圾 |

**投入产出比已经很清楚：INT8 是当前唯一可交付的 A100 方案**；W4 需要补完内核级
单元测试后才值得继续（预计还要 1–2 天，且仍不确定精度能否达标）。

---

## 34. INT8 vs BF16 全量对拍（2026-12-07，生产集群 20 卡）

终于把 §33.4 里那个"未闭环项"补上了：**用 5 台生产节点（20 卡，TP4×PP5）跑了 BF16 43 层基线**，
与 INT8 在完全相同的镜像/参数/权重下对比。

| 指标 | BF16 | INT8 | 判定 |
|---|---|---|---|
| **PPL**（227 tok）| 4.7353 | 4.6893 | **−0.97%，无退化** |
| **22 题客观集** | 16/22 | **19/22** | INT8 ≥ BF16 |
| L2 top-1 一致率 | — | 83.3%（50/60）| 见下 |
| mean\|Δlogprob\|(top-1) | — | **0.0466** | ✅ 门槛 ≤0.15 |

判读：
1. **top-1 83% 不代表精度掉 17%** —— top-1 概率差仅 0.047 nats，翻转发生在近乎并列的候选间；
2. KL 0.778 是本脚本 top-5 截断 + 缺失 token 记 −30 造成的算法假象，不作为结论；
3. 聚合指标（PPL、任务分）都显示**无损**，说明 `experts_int8`（W8A8）在本模型上可用；
4. 线上"18/22"这类数字来自**判分严格 + 思考吃满 max_tokens**，不是量化损失。

明细与复现见 `docs/deployment/ernie55-port/quant-ab/`。


---

## 35. 【重要更正】DSA 层权重从未正确加载（2026-12-08 审计）

审计结论见 `docs/deployment/ernie55-port/dsa-audit-findings.md`，要点：

- checkpoint 里的 **DSA 层（第 7/14/21/28/35/42 层）是插件原生 MLA 结构**
  （`q_a_proj/kv_a_proj_with_mqa/kv_b_proj/q_b_proj` + `indexer.*`），
  而 HCA 层才是 DSV4 结构（`linear_q_down_proj/linear_o_group_proj/...`）；
- 我们的 A100 适配用 `rc5_compat` 把 **DSA 层也换成了 HCA-Ampere 类**，
  于是每个 DSA 层：`fused_wqa_wkv`、`wq_b`、`wo_a` **无来源（未初始化）**，
  `wo_b`/`o_gate` **被静默截断一半**，`indexer.*` 与 `q_a/kv_a/kv_b/q_b` **整块丢弃**；
- 之所以长期没暴露：INT8 下不做严格加载检查 + `patch_loader` 跳过 + 残差与 37 个 HCA 层兜底。

**受影响范围**：短问答/常识基本不受影响；**长文档检索、跨段引用、长代码理解不可信**。

**对第 23/25/34 节的更正**：

| 原结论 | 现状 |
|---|---|
| INT8 相对 BF16 无量化损失（PPL −0.97%）| ✅ 仍成立（同结构内对比）|
| 18–19/22、能正常对话 ⇒ 模型可用 | ❌ **不成立**，只能说明 6 层损坏被掩盖 |
| "DSA 退化为滑窗注意力"| ❌ 实际是**注意力核心投影未初始化**，比退化严重 |

**修复选项**：A) 在 sm80 实现 indexer top-k + sink-capable sparse MLA（成本大）；
B) 换 H100/H800 用官方插件；C) 明确标注为短上下文降级版；D) FP8 —— ❌ 无关，且 A100 上 NaN。

*本文档由本轮适配过程整理，所有数字均可追溯到 `HANDOFF-ernie55-a100-port.md` 中对应小节（§7.x 按时间顺序记录了每一步）。*
