# ERNIE 5.5-Flash 在 ARM + 4×A100-40G 上的适配报告

> 结构化复盘（坑/根因/解法）见 [`../../ernie55-a100-port-retrospective.md`](../../ernie55-a100-port-retrospective.md)。

> 结论先行：**引擎适配成立，可以部署**。量化产物这条线**尚未通过数值验收**，属于独立的"量化转换器"工作项。
> 详细技术与踩坑记录见 [`HANDOFF-ernie55-a100-port.md`](../../../HANDOFF-ernie55-a100-port.md)（994 行）。

---

## 1. 结论汇总

| 问题 | 结论 | 证据强度 |
|---|---|---|
| 我们的推理引擎能适配 ERNIE 5.5-Flash 吗？ | **能** | 强（架构/KV/前向/采样/MTP 全部实机验证） |
| 1M 上下文需要几台机器？ | **不是 1M 决定的**，由权重大小决定 | 强（实测 KV ≈1.25 KB/token） |
| 需要多少台 4×A100-40G？ | BF16 **4 台** / FP8·W8 **3 台** / W4A16 **2 台** | 强 |
| FP8 权重能直接在 A100 上用吗？ | **能**（MoE 自动落到 Marlin W8A16） | 中（选定路径，未做完整端到端） |
| 自产 W4A16 量化产物能用吗？ | **暂不能**，加载格式已打通但数值未对齐 | 见第 5 节 |

---

## 2. 环境与硬约束

- 硬件：**ARM (aarch64) + 每台 4×A100-PCIE-40GB**，无 H100/B200
- 引擎：gpustack fork `arm64-sm80-20261021-1441-b5558c8f`（vLLM 0.13.2 派生）
- 官方插件 `baidu/vLLM-ERNIE` 固定依赖 `vllm==0.32.0`，**aarch64 无 wheel**，因此必须用 fork + 兼容垫片
- 上游 vLLM 无 ERNIE 支持，sm80 稀疏 MLA 的 PR 已关闭 → **fork 是唯一可行路径**

**两个必须记住的使能条件**：

```bash
VLLM_KV_CACHE_LAYOUT=BLNHC   # 否则 packed KV 分组报 "page size not divisible"
PYTHONPATH / 插件形态          # 兼容垫片，见第 4 节
```

---

## 3. 已完成的验证（全部实机）

| 项目 | 结果 |
|---|---|
| 权重完整性 | FP8 268.6 GiB / BF16 533.6 GiB，140/140 文件字节校验通过 |
| 单卡起服务（真实 43 层拓扑） | ✅ 出 token |
| 1M 上下文容量 | ✅ 单卡 KV 池 10,245,476 token，≈9.8 个并发 1M 请求 |
| ECHO/MTP 投机解码 | ✅ `spec_decode_num_drafts_total=31` |
| 层内数值对拍（mHC / SiTU / VHA / dense MLP） | ✅ 相对误差 1.9e-3 ~ 3.9e-3 |
| fp8_sm80 编码器 | ✅ 与 torch cast **bit-exact**（2.2M 样本） |
| **多节点 8 卡聚合** | ✅ 2 节点 TP4×PP2，KV 61,883 token，completion 正常返回 |
| 官方 FP8 量化配方复现 | ✅ `2^ceil(log2(amax/448))` + RTN，256 块 100% 复现 |

---

## 4. 多节点可用配方（已验证）

| 环节 | 做法 | 不这么做会怎样 |
|---|---|---|
| 容器 | `mknode.sh`：带 `NCCL_IB_HCA` / `NCCL_IB_GID_INDEX=3` / `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` / `VLLM_HOST_IP` | 跨节点 `NCCL error` |
| 垫片 | 打成 **vLLM general plugin**（`ernie_compat` 包） | 用 `sitecustomize` 会拖慢 ray daemon，`ray start` 超时 |
| 架构注册 | `regpatch.py`：`vllm/models/ernie55_bridge.py` + `_VLLM_MODELS` 静态注册 | ray worker / inspection 子进程解析不到架构 |
| 两节点路径 | 模型目录路径必须一致 | worker 找不到权重 |
| 执行器 | **`VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1`** | v1 的 compiled-DAG 在本集群跨节点不通（`'0' is not in list`） |

启动骨架：

```bash
vllm serve <model> --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --max-model-len 8192 --block-size 256 --gpu-memory-utilization 0.75 --enforce-eager
```

---

## 5. 量化（W4A16）现状：**未通过验收**

### 已完成

- 选型实测（27 个真实专家张量，相对 Frobenius 误差）：
  W4 g64 非对称 **10.0%** / W8 g128 非对称 **0.62%** / 官方 FP8 **2.68%**
- 全量产物：128 分片 / 153 GB / 66,048 个量化张量，反解误差 **9.103%**
- 词表/分词器 bug 已修（模板把 `<|ERNIE_MASK|>` 当 BOS，应为 `<|ERNIE_BEGIN|>`）

### 未通过

用同一 4 层模型的 **BF16 与 W4A16 输出对拍**（top-1 logprob 一致率）：

| 版本 | 修复 | top-1 一致率 |
|---|---|---|
| 初始 | — | 4.2% |
| +routed_experts 命名 + 直接 copy | | 2.1% |
| +shared_experts 量化 | | **14.6%** |
| +weight_shape / 去掉多余 zp | | 12.5% |

4bit group-64 的合理期望是 **90%+**。当前 ~13% 说明**仍有结构性错误**，不是精度损失。

### 已排除

- zero-point 约定（对称/非对称同样差）
- nibble 位序（翻转后输出逐位相同）
- 分词器 BOS（已修，且不影响对拍）
- 提示格式（同一提示 BF16 侧同样"不通顺"，因为只有 4 层）

### 下一步（供接手者）

用 4 层 dummy 模型导出**完整参数清单**与产物做差集（`diff_params.py` 已可运行），当前差异：

```
MISSING: experts.routed_experts.w13_weight_shape [E,2]（已补）
         lm_head.multimax_* / hc_head_* / rotary cos_sin_cache / vha.m（运行期 buffer，可忽略）
EXTRA  : （对称配置下不再产生 zero_point）
```

剩余怀疑点：**路由专家的 packed 布局**（`[E, K/8, N]` 的内部顺序）或 **scale 布局** `[E, K/g, N]` vs `[E, N, K/g]`。
最有效的定位方式：单层 MoE 的 kernel 输出 vs torch 反量化参考，逐元素比较。

---

## 6. 工作项清单（可排期）

### WI-1 部署官方 FP8 / W8A16（**建议立刻做**）

| 项 | 内容 |
|---|---|
| 目标 | 在生产前把 ERNIE 5.5-Flash 跑在 3 台 × 4×A100-40G 上 |
| 依据 | 引擎适配与多节点均已验证（§3）；FP8 权重 MoE 自动落 Marlin |
| 做法 | 按 §4 配方起 2~3 节点；模型直接用 `/root/Models/ERNIE-5.5-Flash-Base-FP8` |
| 验收 | ① `Application startup complete`；② 正常英文续写（如 "The capital of France is" → " Paris"）；③ 100 条 prompt 的输出与团队既有基准一致 |
| 风险 | FP8 268 GiB / 8 卡 = 33.5 GiB/卡，需两台节点各 ≥35 GiB/卡空闲 |

### WI-2 W4A16 量化对齐（**独立攻关，需插件作者输入**）

| 项 | 内容 |
|---|---|
| 目标 | BF16 vs W4A16 的 **top-1 logprob 一致率 ≥90%**（当前 12.5–14.6%） |
| 卡点 | 需要插件作者确认三件事（见下） |
| 验收 | ① `cmp_golden.py` 报 top-1 ≥90%、mean \|Δlogprob\| ≤0.1；② 43 层全量能输出正常英文；③ `diff_params.py` 差集为空（除运行期 buffer） |
| 预估 | 拿到确认后 2–4 轮；否则需自建 `set_forward_context` 做层内 A/B，约 5–8 轮 |

**需要确认的三个问题**：

1. `experts.routed_experts.w13_weight_packed` 的**内部布局**：`[E, K/8, N]` 中 N 维是否还需按 8 分组交错？scale `[E, K/g, N]` 还是 `[E, N, K/g]`？
2. `w13_weight_shape` / `w2_weight_shape` 在**运行时**是否被使用（决定缺失是否影响数值）？
3. `indexer.*` 张量（如 `attn.indexer.k_norm.bias`）在 **Ampere 后端**是否必需？我们目前会跳过它们（`patch_loader.py`）。

**排查历史摘要**（避免重复劳动）：
- 已排除：zero-point 约定、nibble 位序（翻转无效）、分词器 BOS（已修）、提示格式、`indexer.*` 缺失
- 已修正两次错误结论：① `initialize_model()` 不加载权重（曾误判"全零/未加载"）；② `loader.load_weights()` 与 `loader.load_model()` 两条入口读数不一致 → **参数级测量不可靠**
- 唯一可信观测：端到端 top-1 一致率 12.5–14.6%（`golden_logprobs.py` + `cmp_golden.py`）

**已有的定位工具**（接手即可用）：`diff_params.py`（参数↔产物差集）、`golden_logprobs.py` + `cmp_golden.py`（一致率）、`wp3_fused.py`（可切换对称/非对称/翻转 nibble）、`mk_bf16_slice.py`（BF16 基线）。

### WI-3 补 WP2a 最后两项（**可选，低优先**）

| 项 | 内容 |
|---|---|
| 目标 | HCA compressor 与 DSA indexer 的 torch 参考实现 |
| 现状 | 其余 5 项已对拍通过（mHC/SiTU/fp8_sm80/VHA/dense MLP） |
| 说明 | 这两块属 fork 共享代码，DSV4 生产在用，风险低于 ERNIE 增量件 |

### 明确不要做的事

- ❌ 用 v1 ray 执行器（compiled-DAG 跨节点不通，报 `'0' is not in list`）
- ❌ 用 `sitecustomize` 形态的垫片（拖慢 ray daemon 到启动超时）
- ❌ 用逐张量加载包装绕过加载错误（会静默漏权重，输出退化成 PAD）
- ❌ 转换脚本全量驻留内存（会把节点压到 OOM 重启，已发生两次）
