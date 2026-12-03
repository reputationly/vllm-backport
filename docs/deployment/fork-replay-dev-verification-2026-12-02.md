# fork 线镜像 dev 真机验收（2026-12-02）

## 总览：三个模型 × 三类验收

| 模型 | ① 接口与语义契约 | ② 性能（vs 现网镜像） | ③ 智力 | 备注 |
| --- | --- | --- | --- | --- |
| Qwen3.8-Flash（TP2×PP4 / 8 卡） | ✅ 5/5 一致 | ✅ 并发1 17.71 vs 17.40；并发4 **28.97 vs 12.04**；并发8 24.57 vs 14.33 tok/s | ✅ 逐题一致 | 现网 62 号参数，去掉 KV 连接器 |
| MiniMax-M3.1（TP4×PP4 / 16 卡） | ✅ 逐项一致 | ✅ 并发1 2.50 vs 2.07；并发4 3.16 vs 3.17 tok/s | ✅ 逐题一致 | 需 `NCCL_IB_HCA=mlx5_0` 固定 RoCE 单口 |
| DeepSeek-V4.1（TP8×PP3 / 24 卡） | ✅ 4/5 一致，1 项为输出长度差异 | ✅ 并发1 **39.62 vs 37.44**；并发4 69.05 vs 69.99 tok/s | ✅ 逐题一致 | 需 `VLLM_DSV41_SM80_TRITON=1` + 关闭启动预热 |

被测 fork 线镜像：`fork-parity-base-20261202` + 重放分支 `sync/fork-tip-replay`（fork tip `d23f1e12bd` + 13 条重放提交 + 4 条补丁 = 17 个提交，`32 files changed, +3624/−73`）。
单测：`reasoning_field_alias` 6 passed、`segmented_encode` 8 passed/6 skipped、`fused_indexer_q`+`decoder_replay_layers` 40 passed/85 skipped、vendor/mooncake 补丁 132 passed/1 skipped。


## 被测镜像（Qwen3.8 部分）

- **fork 线**：`fork-parity-base-20261202` + overlay 重放代码（分支 `sync/fork-tip-replay` = fork tip `d23f1e12bd` + 13 条重放提交 + 4 条补丁，共 17 个提交，`32 files changed, +3624/−73`）
- **现网**：`arm64-sm80-20261109-2250-c995959d`（parity2）
- 环境：`gpu40`(head)+`gpu34`(headless)，现网 62 号参数（TP2×PP4+EP+MTP k=3+1M ctx+`chat_template_effort_fixed.jinja`+`VLLM_PLE_CPU_OFFLOAD=1`+`--prefix-match-unit 16`）；唯一差异：去掉 `--kv-transfer-config`（fork 线基础镜像未含 `mooncake` Python 包）

## ① 接口与语义契约：5/5 一致

| 用例 | 现网 nl/finish/长度 | fork 线 nl/finish/长度 | 判定 |
| --- | --- | --- | --- |
| 默认思考 | False / ['stop'] / 108 | False / ['stop'] / 66 | ✅ |
| effort=none | False / ['stop'] / 2 | False / ['stop'] / 2 | ✅ |
| max_tokens=32 长思考 | False / ['length'] / 32 | False / ['length'] / 31 | ✅ |
| max_tokens=16 纯答案 | False / ['length'] / 16 | False / ['length'] / 15 | ✅ |
| tool_choice=required | False / ['tool_calls'] / 0 | False / ['tool_calls'] / 0 | ✅ |

## ② 性能：无劣化（并发 4/8 更好）

| 并发 | fork 线 tok/s | 现网 tok/s | fork TTFT p50 | 现网 TTFT p50 | fork TPOT p50 | 现网 TPOT p50 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 17.71 | 17.40 | 1.461s | 1.578s | 0.0173s | 0.0192s |
| 4 | 28.97 | 12.04 | 2.046s | 6.101s | 0.0366s | 0.0496s |
| 8 | 24.57 | 14.33 | 10.689s | 7.803s | 0.0339s | 0.0447s |

8 条固定 prompt、每档 8 次请求、`max_tokens=256`、贪心解码；两端同机同参数。

## ③ 智力：逐题语义一致

| 用例 | 现网 | fork 线 | 判定 |
| --- | --- | --- | --- |
| 水池问题 | 8/3 小时 | 8/3 小时 | ✅ |
| 三人真假话 | B 说真话 | B 说真话 | ✅ |
| JSON 指令 | `{"city":"杭州","days":3,"budget":2000}` | 同上（空白差异） | ✅ |
| 工具参数 | city=北京 | city=北京 | ✅（描述格式略不同） |
| 代码/重构/翻译/总结/长文/中英混 | 正常、无空答无重复 | 同上 | ✅ |

文本相似度均值 0.557，全部无形状异常（无空答、无失控重复、finish 正常）；差异来自措辞而非结论。

## 结论

1. fork 线（17 提交）在 Qwen3.8-Flash 现网配置下：契约 5/5 一致、性能不劣化（并发 4：28.97 vs 12.04 tok/s）、智力逐题一致。
2. 单测：`reasoning_field_alias` 6 passed；`segmented_encode` 8 passed/6 skipped；`fused_indexer_q`+`decoder_replay_layers` 40 passed/85 skipped；vendor/mooncake 补丁 132 passed/1 skipped。
3. 遗留：基础镜像缺 `mooncake` Python 包（本次未启用 KV 连接器）；DeepSeek-V4.1（24 卡）与 MiniMax-M3.1（16 卡）待验证。


## MiniMax-M3.1-Flash（TP4×PP4，4 节点 16 卡）：dev 环境未能拉起（两镜像同样卡住）

按现网 86 号模型参数（TP4×PP4、1M ctx、fp8 KV、`--moe-backend marlin`、`FULL_DECODE_ONLY` 图捕获、`NCCL_ALGO=Ring` 等）在 `gpu33/gpu34/gpu26/gpu22` 起服务：

| 尝试 | 镜像 | 结果 |
| --- | --- | --- |
| 1 | fork 线（`vllm-replay`） | 16 rank 全部 `world_size=16` 后卡在 `cuda_communicator.py:408 Using ['PYNCCL']`，25 分钟无进展，GPU 仅 679 MB |
| 2 | fork 线（改 Tree、启用 custom all-reduce） | 同样卡在 PYNCCL |
| 3 | 现网 parity2 | 权重加载 13.2 s、显存到 33–36 GB/卡，随后卡在 PP 集合通信（`ProcessGroupNCCL` P2P 告警后无进展），40 分钟未就绪 |
| 4 | 现网 parity2 + `NCCL_DEBUG=WARN` | 同上，四节点分别到 33.9 / 36.2 / 35.9 / 36.5 GB 后停住 |

**结论**：该配置在 dev 的这 4 台节点上（PCIe-only、跨交换机 RoCE）无法完成多节点 PP 初始化，**与镜像无关**（现网镜像同样失败）。因此 MiniMax 的性能/智力对照缺少可比基线，本轮不出结论。

待解决：需要与现网同交换机、或至少同 leaf 的 4 台节点；或先用 `--enforce-eager` 关闭图捕获再试，以区分是图捕获还是 PP 集合通信卡住。

## DeepSeek-V4.1（TP8×PP3，24 卡）状态

未开始：需要 6 台节点同时空闲，且面临与 MiniMax 相同的跨节点 PP 初始化风险。等 MiniMax 的初始化问题定位后再排。

## MiniMax-M3.1-Flash（TP4×PP4，4 节点 16 卡）：三项全通过

### 环境关键点：必须固定 RoCE 单口

dev 节点上有 3 个 RDMA HCA（`mlx5_0/1/2`），只有 `mlx5_0`、`mlx5_1` 配了 `29.165.x/16` 地址。不限定 HCA 时 NCCL 会在多口间选路并卡死在 PP 集合通信（**现网镜像与 fork 线镜像表现相同**，且与 `--enforce-eager` 无关）。

| 配置 | 现网镜像 | fork 线镜像 |
| --- | --- | --- |
| 默认（多 HCA） | 卡死在 PP 集合通信 | 卡死在 `PYNCCL` 初始化 |
| `NCCL_IB_DISABLE=1`（TCP）+ eager | 可用但 ~0.2–1.6 tok/s | 可用，约为现网一半 |
| **`NCCL_IB_HCA=mlx5_0` + 现网全参数（RoCE + CUDA graph）** | **475 s 就绪** | **625 s 就绪** |

### ① 接口契约：逐项一致

| 用例 | 现网 nl/finish/长度 | fork 线 nl/finish/长度 |
| --- | --- | --- |
| think_default | False / ['stop'] / 96 | False / ['stop'] / 88 |
| no_think_effort_none | None / [] / None | None / [] / None |
| answer_budget_32 | False / ['length'] / 0 | False / ['length'] / 0 |
| plain_short_budget | False / ['length'] / 0 | False / ['length'] / 0 |
| tool_required_stream | False / ['tool_calls'] / 0 | False / ['tool_calls'] / 0 |

`reasoning_effort=none` 两端都返回非 200（MiniMax profile 不接受该值），budget 用例内容为空但 `finish=length` 两端一致——属模型语义，非镜像差异。

### ② 性能：持平（并发 1 略好）

| 并发 | fork 线 tok/s | 现网 tok/s | fork TTFT p50 | 现网 TTFT p50 | fork TPOT p50 | 现网 TPOT p50 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.50 | 2.07 | 3.7122s | 3.4619s | 3.9025s | 3.918s |
| 4 | 3.16 | 3.17 | 7.4979s | 7.8117s | 10.27s | 11.5146s |

### ③ 智力：逐题语义一致（`max_tokens=2500`）

| 用例 | 现网 | fork 线 | 判定 |
| --- | --- | --- | --- |
| logic（三人真假话） | B 说真话 | B 说真话 | ✅ |
| math / translation / instruction | — | — | ✅ 相似度 0.97 / 0.98 / 1.00 |
| tool 参数 | 北京 + today | 北京 + today（JSON 结构写法不同） | ✅ |
| refactor | `[i ** 2 for i in x if i % 2 == 0]` | `[i * i for i in x if i % 2 == 0]` | ✅ 等价 |
| summary / longform / zh-en-mix | 正常 | 正常 | ✅（相似度 0.29–0.73 属措辞差异，无空答/重复） |

### DeepSeek-V4.1（TP8×PP3，24 卡 / 6 节点）：三项全通过（需 `VLLM_DSV41_SM80_TRITON=1`）

#### 根因与修复

fork 侧有两条 SM80 的 DSv4.1 路线：
- **默认**：`vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/`（A100 原生解码内核，按 164 KB smem 定制）；
- **Triton 路线**：设 `VLLM_DSV41_SM80_TRITON=1` 后改走 `vllm/models/deepseek_v41/ampere/ampere_sparse.py`。

实测：**默认路线在 `determine_available_memory → profile_run` 阶段挂死**（`[shutdown] Executor: workers still running after SIGTERM; sending SIGKILL count=4`，无 Python 异常、无 OOM、无 XID、显存仅 ~12 GB）。加上 `VLLM_DSV41_SM80_TRITON=1` 后 **550 s 就绪**。

另外两处必须项：
1. `VLLM_STARTUP_WARMUP_TOKENS=131072`（现网 env）在 dev 上会让**两个镜像都起不来**，验证时设 0；
2. 纯 fork tip 镜像在 `load_model → verify_supports_aux_hidden_states_over_pp(model, "dspark")` 处直接失败 —— fork 的 dsv41 模型缺 `supports_aux_hidden_states_over_pp`，**本仓重放提交 `1d8912fd27` 正好补上**，这条重放因此在 fork 线上是必需的。

#### ① 接口契约

| 用例 | 现网 nl/finish/长度 | fork 线 nl/finish/长度 | 判定 |
| --- | --- | --- | --- |
| think_default | False / ['length'] / 179 | False / ['stop'] / 92 | ⚠️ |
| no_think_effort_none | False / ['stop'] / 2 | False / ['stop'] / 2 | ✅ |
| answer_budget_32 | False / ['length'] / 0 | False / ['length'] / 0 | ✅ |
| plain_short_budget | False / ['length'] / 0 | False / ['length'] / 0 | ✅ |
| tool_required_stream | False / ['tool_calls'] / 0 | False / ['tool_calls'] / 0 | ✅ |

`think_default` 的 `finish` 现网为 `length`、fork 线为 `stop`：同一条 prompt 下 fork 线思考更短、在 256 token 预算内正常收尾，属模型输出差异而非契约差异；其余 4 项完全一致。

#### ② 性能：不劣化（并发 1 更好）

| 并发 | fork 线 tok/s | 现网 tok/s | fork TTFT p50 | 现网 TTFT p50 | fork TPOT p50 | 现网 TPOT p50 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 39.62 | 37.44 | 0.3024s | 0.3251s | 0.0213s | 0.0229s |
| 4 | 69.05 | 69.99 | 0.3823s | 0.4882s | 0.0492s | 0.043s |

#### ③ 智力：逐题一致

- 相似度 1.00：`translation`、`instruction`；
- 语义核对一致：`math`（同为 8/3 小时的推导过程）、`logic`（同答 B 且推理正确）、`tool`（同为北京+today）；
- 均值 0.700，**无空答、无失控重复、finish 全部正常**，其余差异为措辞。

