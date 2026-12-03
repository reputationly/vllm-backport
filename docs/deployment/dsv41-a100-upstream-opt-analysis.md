# DSv4.1-Flash 在 A100(40G) 上的上游优化：逐条代码核查与可摘清单（2026-12-03）

核查口径：不是看 PR 标题，而是回到 `backport/master`（`d23f1e12bd`）与 `origin/master`（`9724c99ecb`）的代码，
确认「是否存在 / 门控是什么 / 在我们这套 **4×A100-40G PCIe、无 NVLink、无 P2P、TP8 跨机 + PP3** 的部署上是否生效」。

我们的基线（本次 dev 实测，同机同参数）：

| 镜像 | c=1 tok/s | TTFT p50 | TPOT p50 | c=4 tok/s | TTFT p50 | TPOT p50 |
| --- | --- | --- | --- | --- | --- | --- |
| 现网 parity2（我们 master 线） | 37.44 | 0.325 s | 22.9 ms | 69.99 | 0.488 s | 43.0 ms |
| fork 线（Triton 路线 + 18 个重放提交） | 39.62 | 0.302 s | 21.3 ms | 69.05 | 0.382 s | 49.2 ms |

（`docs/deployment/tools/perf_probe.py`，8 prompt × 每档 8 请求 × max_tokens=256。两镜像基本持平。）

## 1. 逐条核查结论

| # | 上游优化 | 代码存在? | 门控 / 条件 | 在我们拓扑生效? | 结论 |
| --- | --- | --- | --- | --- | --- |
| 1 | #66497 CuTe DSL 原生 SM80 内核包（indexer / sparse MLA / mHA / GEMV / all-reduce / all-gather） | 是（`vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/`，19 个文件） | `capability.to_int() == 80` **精确等于** 80 | **目前不能**：我们实测这条默认路线在 24 rank `profile_run` 阶段**挂死**（详见 `dsv41-fork-sm80-hang-rootcause.md`），所以才用 `VLLM_DSV41_SM80_TRITON=1` 绕开 | 想要它的 kernel 收益，**必须先修那个 hang** |
| 2 | TwoShot / Lamport all-reduce、并排 all-gather | 是（`custom_all_reduce.py`、ampere `all_reduce.py`/`all_gather.py`） | 自定义 AR 需 `fully_connected = current_platform.is_fully_connected(...)`；`world_size>2 且非 fully_connected` 直接回退 | **不能**：4×A100-PCIe 单机 + 无 P2P ⇒ 非全互联，且现网本来就带 `--disable-custom-all-reduce` | 存量不可用（这块在我们 profile 里占 ~52.5%） |
| 3 | indexer：按行实际宽度做 top-k、候选块只打分 2048×8 | 是（ampere `indexer.py` / `indexer_metadata.py` / `cand_logits.py`） | 属 #66497 原生包 | **不能**（同 #1）；Triton 路线 `ampere_sparse.py` 里**没有**这些（grep 零命中） | 与 #1 绑定 |
| 4 | prefill mHC 投影上 tensor core | 是（ampere `mhc*.py`） | 属 #66497 原生包 | **不能**（同 #1） | 与 #1 绑定 |
| 5 | `--kv-cache-dtype nvfp4_ds_mla`（528 B SWA + 288 B NVFP4 记录，容量 +44%） | 是，**且在 Triton 路线**上：`ampere_sparse.py` 的 `supported_kv_cache_dtypes` 显式追加 `nvfp4_ds_mla` | 需要在 Triton 路线（我们正在走的那条） | **可以，但要动版式**：改 `config/cache.py` 注册 + 记录编解码 + 前缀缓存/Mooncake 键 | 唯一能直接换容量的项，中等工作量 |
| 6 | PP 跨 stage KV 记录 relay（`supports_pipeline_relay`、`copy_pipeline_cache_rows`） | 是（`deepseek_v41/common/ops/fused_compress_quant_cache.py:422`） | 绑定 fork 的 PP relay 设计（backend 声明能力位 + 记录级 copy） | **不能单独摘**：我们 master 的 PP relay 在引擎层（`v1/worker/gpu/pp_utils.py`、`model_runner.py`），机制不同；摘过来等于重构我们的 PP KV 通路 | 若将来换底座则随底座获得 |
| 7 | #82 SM8x 上 spec decode 优先 FLASHINFER | 是（`platforms/cuda.py` +28、`selector.py` +7、测试 +49） | 仅当 `spec_decode 开启` 且 `has_flashinfer`；显式 `--attention-backend` 仍优先 | **对我们 DSv4.1 无效**（已实测）：DSpark 的 draft 对 `deepseek_v4/v41` **直接继承 target 的 backend**（`v1/worker/gpu/spec_decode/dspark/utils.py:16-29`），根本不走 FA2/FLASHINFER 这条路 | 已实现在 `feat/sm8x-spec-flashinfer`（54 行 + 7 个单测全过），但对 DSv4.1 是 **no-op**；对 draft 用 FA2 的模型（如 dense 注意力 + EAGLE）才可能有意义 |
| 8 | DeepInfer | 否：README 只支持 SM100 / Ascend 950，全仓无 sm80 判定 | — | 不适用 | 只能借引擎侧设计（PD 分离、分级调度） |

## 2. 关键实证：为什么「#66497 的 kernel 收益」现在拿不到

本次迁移已经在 fork 线上完整跑过 DSv4.1（24 卡 TP8×PP3、现网 81 号参数）：

- **默认（=#66497 原生包）**：24 rank 就绪、48/48 分片加载完，卡在 `determine_available_memory → profile_run`；
  worker 无异常、无 OOM、无 XID，被 executor 超时 SIGKILL（`workers still running after SIGTERM`）。
- **`VLLM_DSV41_SM80_TRITON=1`（Triton 路线）**：550 s 就绪，三项验收全过。

也就是说：**上游那套 A100 加速内核，在单机 8 卡 NVLink（PR 的测试条件）之外，在我们的 24 卡 PP 组合上还没被验证过，我们这次实测是挂死。**

## 3. 建议的摘取顺序（按「收益/风险」）

| 顺序 | 项 | 改动量 | 预期 | 风险 |
| --- | --- | --- | --- | --- |
| 1 | #82 SM8x spec decode 优先 FLASHINFER | ~35 行 + 测试 | DSpark 长上下文 decode（FA2 对多 token verify query 不能切 KV） | 低；显式 backend 仍可覆盖 |
| 2 | 先修 #1 的 native route hang（内核级调试） | 未知 | 修好才谈 indexer/mHC/GEMV 那批（我们 profile 里可触达约 24%） | 高，需要 gdb/逐 kernel 二分 |
| 3 | `nvfp4_ds_mla` KV（Triton 路线） | 中等 | 同卡数 KV 容量 +44%（上游 8×A100 实测 4.72M→6.80M tokens） | 中：版式/前缀缓存/Mooncake 键都要过 |
| 4 | PP KV relay | 大 | 属底座能力 | 高：等于重构我们引擎层 PP relay |

## 4. 与「换底座」的关系

- 换底座（fork tip）能一次拿到 #66497 + 11-27 修正批次 + `VLLM_DSV41_SM80_TRITON` 开关；
  我们已完成这件事并验证了三个模型（见 `fork-replay-dev-verification-2026-12-02.md`）；
- 但**即便换到底座，我们的 DSv4.1 也只能跑 Triton 路线**（native 路线挂死），
  所以 #66497 那批 kernel 的收益在换底座后**依然拿不到**；
- 结论：**换底座 ≠ 拿到 A100 kernel 加速**。要拿那部分，必须先解决 native route 在我们拓扑上的挂死。


## 5. #82 的真机验证结果（2026-12-03）

已在 master 上实现（分支 `feat/sm8x-spec-flashinfer`，`vllm/platforms/cuda.py` +54 行 + 7 个单测，单测在 parity2 镜像内 **7 passed**），并产出打补丁镜像 `parity2-sm8x-specfi` 在 dev 6 节点跑了 DSv4.1（24 卡、现网 81 号参数）：

- 服务正常起来（575 s 就绪）；
- 但**补丁的判定分支从未被执行**（加了临时诊断日志，日志零命中；而 patch 的标记字符串确认已进镜像）；
- 原因在代码里：`vllm/v1/worker/gpu/spec_decode/dspark/utils.py` 的 `_resolve_dspark_attention_backend()` 对 `deepseek_v4` / `deepseek_v41` 的 draft **直接返回 target 的 backend**，我们的 target 是 MLA sparse（`TRITON_MLA_SPARSE_DSV41`），draft 跟着用它 —— **FA2 根本不在链路里**。

所以 #82 的前提（"FA2 对多 token verify query 不能切 KV"）**不适用于我们的 DSv4.1 + DSpark**。该补丁保留价值仅在于未来给"draft 用 FA2"的模型（dense attention + EAGLE 类）用，对当前三个模型是 no-op。

结论修正：**A100 侧目前没有"低风险可摘即得"的加速项** —— 唯一剩下的是 (a) `nvfp4_ds_mla` 换容量、和 (b) 修 #66497 native route 挂死之后的 kernel 收益。前者不需要动内核，后者需要内核级调试。


## 6. `nvfp4_ds_mla` KV 实测结果（2026-12-03，fork 线）

### 6.1 为什么只在 fork 线上做

我们 master（09-10 base）里 DSv4.1 的 KV 记录**只有 584 B 一种**（`deepseek_v4_1/common/ops/fused_compress_quant_cache.py:250`
硬断言 `shape[-1] == 584`），而 528 B MXFP8 / 288 B NVFP4 记录是上游 4 个提交带进来的
（`e6eb0d120c`、`d6a1677d55`、`f8460ef236`、`896a423240`）：fork 的同一文件 818 行 vs 我们 386 行。
`nvfp4_ds_mla` 在我们 master 里只被 `flashmla_sparse`（注释写明 SM100 only）和 csrc
`nvfp4_ds_mla_cache_kernels.cu` 使用，A100 Triton 路线不认。

因此**在我们 master 上加它 = 连带移植整套 V4.1 KV 记录格式 + SM80 FP4 解码内核 + 前缓/Mooncake 页尺寸**，
不属于「摘一条优化」的量级。fork 线已有全部前置条件，只需要一个参数。

### 6.2 实测（fork 线镜像，24 卡 TP8×PP3，现网 81 号参数，`VLLM_DSV41_SM80_TRITON=1`）

启动日志确认走的是我们那条 Triton 路线：

```
Using DeepSeek's nvfp4_ds_mla KV cache format.
attention | TRITON_MLA_SPARSE_DSV41 [kv_cache=nvfp4_ds_mla]
```

| dtype | Available KV memory | **GPU KV cache size** | 1M 请求并发 | c1 tok/s | c1 TPOT p50 | c4 tok/s | c4 TPOT p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fp8`（基线） | 21.86 GiB | **1,533,549 tokens** | 1.46x | 38.47 | 21.7 ms | 59.37 | 59.0 ms |
| `nvfp4_ds_mla` | 21.86 GiB | **2,128,024 tokens** | 2.03x | 39.25 | 21.8 ms | 61.82 | 60.1 ms |
| 变化 | — | **+38.8%** | +39% | +2% | 持平 | +4% | 持平 |

同会话前后两次测量，排除冷热差异。上游在 8×A100 TP8 上给的是 +44%（4.72M→6.80M），我们这套 24 卡 PP3 配置是 +38.8%，同量级。

### 6.3 正确性

- **接口契约**：5 项与 fp8 完全一致（前导空行、`effort=none`、两个 budget 用例、`tool_calls`）。
- **智力**（10 题，贪心解码）：均值相似度 0.604（fp8 基线对现网是 0.700），无空答空转、无失控重复；
  唯一形状异常是 `tool` 题**思考过长吃满 2500 预算**导致 content 为空 —— 该题在 fp8 下也很不稳定
  （两次跑 reasoning 分别 4233 / 5688 字符），并非 nvfp4 独有。
- **未做**：GSM8K/评测集级别的精度对照（上游声称 nvfp4 记录 GSM8K 0.99）。FP4 量化 KV 必然改变数值，
  上生产前应补一次基准评测。

### 6.4 结论与建议

1. **容量收益真实且可观**：同显存下 KV +38.8%，1M 请求并发从 1.46x 提到 2.03x，性能无退化。
2. **只在 fork 线可得**；我们 master 线要拿到，得先移植 V4.1 KV 记录格式（多天工程）。
3. **上生产前必须补精度评测**（GSM8K 或你们的评测集），并验证与 Mooncake KV 传输、前缀缓存的兼容
   —— 本次服务没启用 KV 连接器（记录页尺寸从 584 B 变成 528/288 B，Mooncake 两端需同镜像）。
