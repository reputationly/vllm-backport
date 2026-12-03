# fork 跟新 Phase 2 进度追踪（2026-12-02 起）

分支：`sync/fork-tip-replay`，基线 fork tip `d23f1e12bd`，worktree `/tmp/wt-replay`。

## 已完成（按落地顺序）

| 提交 | 原提交 | 类型 | 说明 |
| --- | --- | --- | --- |
| `bd0936e794` | `557c850d06` | 机械应用 | A100 后端补融合多步草稿 decode |
| `7d09aaa88c` | `566e84afba` | 机械应用 | `XPUMLASparseMetadata` 补 `prefill=None` |
| `21cdd55553` | `961396034c` | 机械应用 | rust 去掉 fork 已无的 `ChatMessage::Custom` |
| `7f598278a5` | `96684c34ce` + `eb3b5e80c8` | 语义移植 | `.gitignore` 忽略内部文档；`X-Oneapi-Request-Id` 优先 |
| `693d740f70` | `5674b790ea` | 语义移植 | `VLLM_STARTUP_WARMUP_TOKENS` 启动长预填充预热 |
| `1d8912fd27` | `afa7bc06e3` | 语义移植 | PP 下转发 DSpark aux hidden states（fork 走 `IntermediateTensors` 键，非 `pipeline_relay`；未移植已废弃的 `collect_remote_aux`） |
| `630d08cb2f` | `4c5a2eba07` | 语义移植 | `VLLM_DSV41_CHECK_TOPK_RAGGED_REUSE` 自检开关 |
| `201e96be4f` | `9b95d40f66` + `b5558c8f71` + `3836653fac` B1/B2 | 语义移植 | 长 prompt 分段并行编码 + 片段级 LRU 缓存（+378/−1，含 9 个用例）；fork 侧新增 `VLLM_DSV41_SEGMENTED_ENCODE`(默认1) / `VLLM_DSV41_ENCODE_CACHE_TOKENS`(5e7) / `VLLM_DSV41_FRONTEND_TIMING`(0) |

## 判定为「fork 已有等价实现」不再移植（C 组内，共 10 条）

`c6db3eb44b`（PP 视觉变体 input_ids）、`6b5d4f4f85`（PLE uint8 gather）、`6dbf6e8874`/`3646a4c773`/`987b527190`（QSA fp8 KV：fork 用 `_maybe_dequant` 更彻底）、`151389f8b0`（MIN_SHARD_TOKENS：fork 改由 ShardQ 承担，默认 1024）、`716c47d333`（KV 空组测试，fork 有等价用例）、`109e740146`（fp8e4nv 软件编码器）、`1352453634`/`4e36c50637`（triton-sparse fp8 KV：fork 用 `e4m3fn_cache_as_u8` 统一收敛）。

作废 1 条：`78d6feef06`（fork 已删除 int8 激活量化路径，`VLLM_MARLIN_INPUT_DTYPE` 进 removed 列表）。

## 第二轮新增（B/D 组）

| 提交 | 原提交 | 说明 |
| --- | --- | --- |
| `8f0c2a5dd0` | `d53605d297` | MiMo-V2 MTP 用满 checkpoint 全部层 + 非链式返回 `(hidden, hidden)`；运行时侧 `multi_module_mtp/speculator.py` 已支持该契约，未改 |
| `662a164315` | `38ceac6de7` | `has_cutedsl()` → `is_cutedsl_supported()`，A100 上该用例改为 skip 而非硬失败 |
| `9b91e1fc43` | `64a4568154`（部分） | `Glm5NextForCausalLM` 补 `packed_modules_mapping`，保住 INT8 `weight_scale` |
| `4da236abc6` | `ee6c2262bf` | `VLLM_REASONING_OUTPUT_AS_REASONING_CONTENT`：`_serialize` 把 `reasoning` 改名为 `reasoning_content`（两个响应协议类）+ 6 个用例 |
| `76e55a86f4` | `3b1a58ff2d`（warmup 半条） | 新增 `deepseek_v41_engram_warmup.py` 并接入 `kernel_warmup.py`；kernel 未改（fork 已自解决按 shape 重编） |

## 真镜像验证（gpu12，`vllm-replay-tests:latest`）

| 测试 | 结果 |
| --- | --- |
| `entrypoints/openai/test_reasoning_field_alias.py` | 6 passed |
| `tokenizers_/test_deepseek_v41_segmented_encode.py` | 8 passed, 6 skipped（parity 用例需真实 tokenizer.json） |
| `kernels/test_fused_indexer_q_rope_quant.py` + `models/test_deepseek_v41_decoder_replay_layers.py` | 40 passed, 85 skipped |
| 6 个改动模块的 import 冒烟（真实 base 镜像 overlay） | 全部 OK |

## C 组状态：27 条已全部处置

分支累计 8 个提交、`11 files changed, +493/−8`，9 个改动 python 文件全部通过 `py_compile`。

**待真机确认的三点**（worktree 无 torch/GPU，只做了静态与 stub 验证）：
1. `VLLM_DSV41_TOKENIZER_PATH` 指向真实 tokenizer 时，分段编码与整串编码 ids 逐位一致（`tests/tokenizers_/test_deepseek_v41_segmented_encode.py` 的 6 组 parity 用例）；
2. `encode_batch` 是否走 batch 分支（否则退化为逐段）；
3. PP + DSpark 能否真起来（只做了代码通路静态推导）。

## 待办（C 组剩余）

- `5610486f59`：fork 已结构性修掉 KV 空组问题，仅剩 `_describe_exception` 可观测性（约 15 行，插到 `vllm/v1/executor/multiproc_executor.py:1169`）。待定：是否算「功能」。

## 两个需要决策的语义缺口（不是移植细节）

1. `151389f8b0` 的收益在 fork 上无处落地：fork 的 prefill 分片是 ShardQ，而 `use_shardq` 只在 flashinfer/flashmla/rocm 路径 opt-in，A100 走的 `TRITON_MLA_SPARSE` 没有。即 **fork 上 A100 既无我们的 indexer prefill 分片、也无 ShardQ**，1M 冷预填充 -42% 的收益等于不存在。若要保住，属于重新移植特性，不在本批重放范围。
2. `6dbf6e8874` 等 QSA/fp8 改动被 fork 用更彻底的抽象替代，行为应等价，但**需要 E2E 对照确认**（放到 dev 验证阶段用真机比）。

## 验证工具（已入库）

- `docs/deployment/tools/stream_probe.py`：流式规则探针（前导空行、答案预算、`finish_reason=tool_calls`）。
- `docs/deployment/tools/perf_probe.py`：TTFT / TPOT / 输出吞吐，多并发档位。
- `docs/deployment/tools/intel_probe.py`：固定 prompt 集 `record` / `compare`，用于智力对照（贪心解码 + 相似度 + 形状异常检测）。


## B/D 组语义核对结果（2026-12-02，第二轮）

核对范围：B 组 10 条 + D 组 8 条（已排除上轮已落地与自研特性覆盖项）。

### 需要写代码（5 条，约 80 行）

| 原提交 | 内容 | 归属 |
| --- | --- | --- |
| `d53605d297` | MiMo-V2 MTP 用满 checkpoint 全部层、非链式喂隐藏状态（约 20 行） | B |
| `38ceac6de7` | `has_cutedsl()` → `is_cutedsl_supported()`，A100 上不再硬失败（1 行） | B |
| `62a782a15d` | 删除 `xhigh` reasoning_effort 别名（约 6 行）——**对外行为收紧，待决策** | B |
| `ee6c2262bf` | `VLLM_REASONING_OUTPUT_AS_REASONING_CONTENT` 别名输出（约 30 行） | D |
| `3b1a58ff2d` | dsv41 Engram 查表 kernel 纳入启动 warmup（约 20 行，网格部分 fork 已自解决） | D |
| `64a4568154` | `Glm5NextForCausalLM` 补 `packed_modules_mapping`（6 行，真 bug） | D |
| `c3d9b403d9` | 仅剩 QuaRot R1/R4 修正，**依附 R4 决策** | D |

### 判定为 fork 已有等价实现（6 条）

`c5353fb361`（PP 微批次草稿覆盖：fork 的 `DraftTokensHandler` 按 req 保存且 `core.py:886` 有 `shares_requests_with` 屏障）、`c16c79a98c`（instance 已带 `capture_inner_cudagraphs`）、`5d5926ed69`/`c818c2388d`（fork 自研 replay 机制为逐函数超集，**不可按我们的 `row_buffers` 签名照搬**）、`9dc8a5d50d`（fork 有专门 fp8-KV scale 测试）、`90cb874da5`（7 个共享符号 fork 全有）、`4f5779d2c7`/`9a0ecc4539`（上游 #55027/#61012 已是 fork tip 祖先）。

### 判定为机制已删除 / 仅适配我方旧 core（3 条）

`c14d2fbf9c`（fork 已无 dummy 模式与 `client_server_address`，改 embedded/standalone-store + `local_hostname`）、`c04ac0d8c1`（纯靠 shim 适配我们 master 旧 core，照搬会改坏 fork）、`ee841094e9`（ruff 修正已随 replay 带入或无对应文件）。

### 两个产品决策（需要 lead 拍板）

1. **`xhigh` 别名**：fork 目前保留 `xhigh → 75`；官方已收敛为 50/75/100。跟官方一致属对外行为收紧（会改变现有调用方的请求接受面）。
2. **QuaRot R4 / `c3d9b403d9`**：fork 已删除 W4A8-int8-Marlin 与 `VLLM_MARLIN_INPUT_DTYPE`，替代方案是 `--quantization humming` + `VLLM_HUMMING_INPUT_QUANT_CONFIG`。我们的 R4（409 行 + 3 个 hook + kunlun manifest）是自有 checkpoint 格式特性，fork 无对应物。需回答：**是否还要在 fork 线上服务 kunlun-compressor W4A8 checkpoint**；是则需真正适配到 humming/CT 链路，否则整条转 OBSOLETE。


## 第三轮补充（2026-12-03）：三项决策落地

### 1. `xhigh` 别名已删除

提交 `a7628668a8`：`vllm/tokenizers/deepseek_v41_encoding.py`（映射表去掉 `xhigh:75`）、`vllm/tokenizers/deepseek_v41.py`（报错文案）、`rust/src/chat/src/renderer/deepseek.rs`（匹配臂与文案）、两处测试断言。
**注意**：rust 侧改动要等下一次 base 重建才生效；生产走 `--tokenizer-mode deepseek_v41` 的 python 路径，已即时生效。

### 2. QuaRot R4 / W4A8 → OBSOLETE（不迁移）

- 这两条（`64a4568154`、`c3d9b403d9`）是给**百度量化的 GLM-5.3-Flash-MoE-W4A8-INT8 checkpoint** 做的 A100 适配（R4 online Hadamard + WNA16 Marlin int8 激活），**该权重从未上现网**；
- 现网 W4A8 跑在昇腾 910B（`vllm-ascend:glm53-kda`），A100 现网跑的是 W4A16 AutoRound；
- fork 已删除 `VLLM_MARLIN_INPUT_DTYPE` 与 int8 激活路径，替代是 `--quantization humming`；R4 的 409 行需按 humming 链路重写，无当前用户 → **不迁移**。
- 例外：`64a4568154` 里给 `Glm5NextForCausalLM` 补 `packed_modules_mapping` 那 6 行已作为真 bug 修复单独落地（`9b91e1fc43`）。

### 3. mooncake 与 lmcache 已装进镜像

隔离网内 pip 不可用官方源，且 LMCache 需从 `wtdcode/LMCache` 源码编译，因此采用「容器内 pip + `docker commit`」产出镜像（不走 Dockerfile builder）：

| 镜像 | 内容 | digest |
| --- | --- | --- |
| `swr…/vllm-backport:fork-base-mc-20261203` | fork base + `mooncake-transfer-engine-cuda13 0.3.14` + `lmcache 0.5.9` | `daa763ae…` |
| `swr…/vllm-backport:fork-replay-mc-20261203` | 上述 + 重放分支 18 个提交的 vllm 代码 | `de537e3a…` |

验证（在镜像内直接跑）：`import mooncake` ✅、`import lmcache` ✅（用的是镜像自带的 torch 2.14）、`vllm.distributed.mooncake_store` ✅、`kv_connector/v1/mooncake_store/connector.py` ✅。

**已知限制**：装的是 **PyPI 官方 lmcache 0.5.9**，而 fork 的 `lmcache_connector.py` 期望 `lmcache.integration.vllm.vllm_v1_adapter`（wtdcode fork 的接口），官方版本没有该模块。从 GitHub 源码编译 fork 版 LMCache 尝试过两次（`--no-build-isolation` 与隔离构建），均在 30+ 分钟未完成。生产 KV 走 mooncake，LMCache 目前不用，故先保留现状并记录。


## 主干切换（2026-12-03 完成）

`master` 已从 09-10 基座切到 fork 基座：

| 项 | 切换前 | 切换后 |
| --- | --- | --- |
| `origin/master` tip | `9724c99ecb`（09-10 base，torch 2.13） | **`98ee68c09e`**（fork tip `d23f1e12bd` + 27 条，torch 2.14） |
| 相对 fork | 领先 190 / **落后 5313** | 领先 27 / **落后 0** |
| 回滚点 | — | tag **`pre-fork-master-20261203`** → `9724c99ecb` |

### 新 master 的 27 条构成

- 18 条代码：13 条语义移植 + 4 条补丁（vendor-parity 0003/0004、mooncake 0001/0002）+ 1 条 xhigh 删除
- 5 条文档/构建快照：42 条 docs 提交里 6 条可 cherry-pick、其余以「我们独有 doc 文件快照」（243 个文件）带入；fork 自己的 docs 保持原样
- docker/CI：只带 fork 里没有的 14 个文件（`docker/build_base_aarch64.sh`、`Dockerfile.aarch64_app`、`docker/cn/mkindex.py`、三个 arm64 workflow），**fork 的 `docker/Dockerfile` 未改动**

### 为什么不是 merge

merge-base 是 09-22；老 master 侧改了 467 个文件、fork 侧 8178 个 → 直接 merge 会是冲突风暴（仓内文档记录过上次尝试 202 个冲突文件）。改用 re-baseline：新 master 从 fork 基座长出来，非代码内容以快照/新文件方式带入。

### 代码等价性验证

```bash
git diff --stat origin/sync/fork-tip-replay..HEAD -- vllm/ csrc/ tests/ rust/ cmake/ setup.py pyproject.toml requirements/
# 空
```

即新 master 的代码与三模型验收全绿的分支**逐字节一致**，之前的验收结果（Qwen 契约 5/5 + 性能更优 + 智力一致；MiniMax 三项全过；DSv4.1 三项全过）直接适用。

### 镜像

`swr…/vllm-backport:master-next-20261203`（digest `51adc567…`）= fork base + mooncake 0.3.14 + lmcache 0.5.9 + 新 master 代码。
后续正式出镜像应基于 `fork-base-mc-20261203`（或重建 base）并跑 GH app 层流水线。
