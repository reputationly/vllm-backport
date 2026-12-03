# fork 同步 · 第 0 步：A100 层资产清点

- 对象：`minimax-m31-a100` 上相对 fork 共同祖先 `559be900` 的 **108 个非 merge 提交**
- 跟随基线（已定）：fork 的 release tag **`v0.14.4`**（= `d23f1e12bd`，2026-11-29），不跟 `backport/master` tip
- fork 远端：`https://github.com/wtdcode/vllm-backport.git`（本地 remote 名 `backport`）

## 判定规则

| 标记 | 含义 | 处置 |
| --- | --- | --- |
| **L2** | A100 40G / sm80 适配，永久差异 | 自留，按主题搬到 `v0.14.4` 基线上，每条要有测试和理由 |
| **回流** | 与显卡无关的通用修复/特性 | 提到 `wtdcode/vllm-backport`，进去了就不再是我们的差异 |
| **L3** | 构建、发布、部署、文档 | 不进 fork，单独一层 |
| **DROP** | fork 已有等价 patch（`git cherry` 判定） | 重放时直接丢 |
| **DROP?** | fork 或上游看起来已有，但 patch 不完全一致 | 需人工确认后丢 |

## 汇总

| 分类 | 条数 |
| --- | --- |
| L2 · A100 自留 | 57 |
| 回流 fork | 13 |
| L3 · 构建/发布/文档 | 30 |
| DROP（确定） | 6 |
| DROP?（待确认） | 8 |
| 合计 | 108* |

\* 有 6 条同时满足「L2 主题」和「DROP?」（见文末待确认项），归类时记在 L2，去重后总数一致。

---

> ⚠️ A–E 是以工作分支 `minimax-m31-a100` 为口径的初版清点。现网实测（§F）表明现网跑的是
> `master@c995959d`，真实差异应为 176 条，请以 **§G** 为准；A–E 仅作历史参考保留。

## A. DROP · fork 已有等价 patch（6 条，直接丢）

| sha | 提交 | 依据 |
| --- | --- | --- |
| `a6832034f4` | Avoid repeated dummy initialization and random CPU Engram fills (#56682) | `git cherry` 判为 patch 等价 |
| `366e0d779b` | Reserve the bonus KV slot for fill-in DSpark (#59105) | 同上 |
| `879c08c4ff` | Fix DSpark graph-padding handling in DeepSeek-V4.1 MoE fused top-k (#59166) | 同上 |
| `33588f6742` | Preserve NaN-scored candidate block indices (#57454) | 同上 |
| `67a296e67e` | [BugFix] Fix is_supported of cutlass FP8 linear (#55884) | 同上 |
| `0358c5c789` | cherry-pick: MiMo 融合 fp8 qkv_proj 的 TP 切分 (#57508) | 同上 |

## B. DROP? · 需要你确认（8 条）

| sha | 提交 | 疑点 |
| --- | --- | --- |
| `42b08c310a` | minimax_m3: import upstream model files at e0d00e4b8e verbatim（102 文件） | fork 11/27 已自己重构 `minimax_m3`（`d5360f6313`），这条"原样导入"大概率整条作废 |
| `35228e6169` | minimax_m3: LUT-decode e4m3fn KV bytes on pre-SM89 Triton | fork 已加 `fp8 KV and fp8 indexer K caches below SM89`，可能覆盖同一路径 |
| `aa80f1ca99` | minimax_m3: `attention_config.minimax_m3_indexer_cp` + sm80-safe init | fork 代码里已有 `minimax_m3_indexer_cp`（5 处命中） |
| `5610486f59` | fix(kv-cache): PP 下空 KV 组不再为别的 stage 的层建张量 | fork `29e66dad46` 同义（fork 自己写的） |
| `3379a4cca1` | Keep the compressor ring out of the null block (#58560) | PR 号已在 fork 提交里出现 |
| `24f8e391e4` | Avoid runtime recompiles of `_ring_slot_mapping_kernel` (#59119) | 同上 |
| `c76885f60e` | Reuse the decode topk ragged metadata across layers (#57434) | 同上 |
| `b3f83c7a7f` / `e05f594fd6` / `7e69a04f49` | GLM5.3 三条 perf（#57458 / #58450 / #57701） | PR 号均已在 fork 出现，建议一并丢 |

## C. 回流 fork · 通用改动（13 条）

| sha | 提交 | 为什么通用 |
| --- | --- | --- |
| `6bd0b07116` | fix(rust): drop ChatMessage::Custom arm missing from the fork enum | **是 fork 自身的 bug**，优先级最高 |
| `c6db3eb44b` | fix(pp): 视觉变体在 PP>1 下起不来（非首段 input_ids 被丢） | 与显卡无关的 PP bug |
| `c5353fb361` | [Structured Output][Spec Decode] PP 微批次下推迟批草稿被覆盖 | 通用正确性 bug |
| `566e84afba` | fix(triton-sparse): XPUMLASparseMetadata 补 `prefill=None` | 字段缺失，与 arch 无关 |
| `d53605d297` | MiMo-V2 MTP 用满 checkpoint 的全部 MTP 层 | 模型加载逻辑，通用 |
| `484ec4e7ce` | cherry-pick: 融合 PLE 残差与 QSA 输出门 (#55309) | fork 已有同名提交，先确认再决定是否丢 |
| `9ff92ea0ab` | skip qlnorm calculation for MHA | 通用 perf |
| `78d6feef06` | marlin_moe: log int8 activation quantization | 日志 |
| `7f0d8ed06f` | modelopt: route NVFP4 packed experts of MXFP8 → CT W4A4 | 量化路线选择，与 arch 无关 |
| `05690e1235` | aiter_ops: port upstream fused_qknorm_idxrqknorm gate + runner | 与上游对齐 |
| `12ed760d60` | mrope: index kernel rows by explicit stride；去掉 contiguous() | 通用 kernel 正确性/性能 |
| `ee6c2262bf` | feat(entrypoints): 可选以 `reasoning_content` 输出思维链 | 通用 API 能力 |
| `5674b790ea` | API 启动预热长预填充（`VLLM_STARTUP_WARMUP_TOKENS`） | 通用运维开关；若只想内部用则改判 L2 |

## D. L2 · A100 40G 自留（57 条，按主题）

### D1. deepseek_v4.1 / dsv41 A100（29 条）

`afa7bc06e3` PP 下转发 DSpark 辅助隐藏状态 · `62a782a15d` reasoning_effort 别名 50/75/100 ·
`2ffd6890c6` 融合多步草稿 decode（#57443 适配）· `557c850d06` A100 后端补多步草稿 decode ·
`1352453634` SM80 per-tensor fp8 KV · `4e36c50637` 稀疏 MLA fp8 KV 保持 uint8 ·
`3b1a58ff2d` Engram 查找 kernel 形状无关网格 + 启动 warmup · `f565294ffe` Ampere prefill 共享 Triton combine ·
`38ceac6de7` fused_indexer_q 单测 cutedsl 门控 · `5132bea899` 编码器/渲染器对齐 1017 参考 ·
`e3113e28ff` combine 等价性与 replay 下界 · `9b95d40f66` 长 prompt 分段并行编码 + 片段级缓存 ·
`ee841094e9` ruff 修正 · `9a0ecc4539` Mooncake Store 用 EAGLE replay 边界保留 SWA tail ·
`4f5779d2c7` MooncakeStore 只处理 prefix-cacheable 组 · `3a7dd07933` encoder 侧 SWA bounded replay ·
`c818c2388d` decoder replay 层执行器 · `5d5926ed69` decoder replay batch 接线 ·
`ce8a3497ce` replay 保留 routed-experts 全部行 · `a87a76c455` decoder replay 进 CUDA graph ·
`c16c79a98c` fake model_state 补 capture_inner_cudagraphs · `dd44903243` WP5 replay/布局/SWA 用例 ·
`b71626d358` SWA bounded replay 跳过自带窗口 KV load · `4c5a2eba07` topk ragged 复用自检开关 ·
`fa3f6306e1` SWA 索引 kernel warmup/decode 补 replay_start · `3836653fac` 返工 B1/B2/B3/B5 ·
`a9e9614abb` Mooncake key 布局单测格式 · `b5558c8f71` 预热 prefill combine kernel + prompt 切分 ·
`fa283ccdb3` 文本字面哨兵按纯文本编码（含 `vllm/tokenizers/deepseek_v41.py` 243 行改动）

### D2. qwen4_exp sm80 fp8 QSA（4 条）

`6b5d4f4f85` PLE CPU 卸载按 uint8 视图 gather · `987b527190` QSA fp8 KV（kernel 内整数位运算展开 e4m3）·
`3646a4c773` fp8 QSA 按 dtype 字符串判定 · `6dbf6e8874` 位移展开 e4m3 + 子类退出 FA dtype 闸门（另有 `484ec4e7ce` 见 C）

### D3. sm80 kernel 与稀疏 MLA（4 条）

`109e740146` deepseek_v32 fp8e4nv 转换改软件编码器 · `151389f8b0` MIN_SHARD_TOKENS 2048→1024 ·
`9ff92ea0ab` 见 C · `4e36c50637` 见 D1

### D4. minimax_m3 sm80（8 条，先去重）

`90cb874da5` 补 M3.1 依赖的共享符号 · `c04ac0d8c1` 模型局部 shim · `e89bb7b747` 融合 kernel 移植到上游 ·
`35228e6169` pre-SM89 LUT 解码 e4m3fn KV · `35d77d9201` sm80 fp8 收尾格式 · `9dc8a5d50d` fp8-KV 测试形状/scale ·
`aa80f1ca99` indexer_cp + sm80-safe init · `42b08c310a` 上游模型文件原样导入（102 文件）
→ 与 fork 11/27 的 `d5360f6313` 高度重叠，先比对再定去留

### D5. glm5next W4A8 sm80（2 条）

`64a4568154` QuaRot W4A8 checkpoint 在 sm80 跑 · `c3d9b403d9` 自动启用 W4A8 int8 激活 + MTP R1/R4

### D6. mooncake / KV 传输（5 条）

`7235babcb5` host staging 开关 · `987587122a` host staging 接线与 cudaMemcpy · `c48697c20a` dummy store 模式 ·
`67a01b09f8` setup_dummy 重试 · `c14d2fbf9c` dummy client_server_address 展开环境变量

### D7. 内部网关（1 条）

`eb3b5e80c8` serve: 优先 `X-Oneapi-Request-Id` —— 内部网关约定，回流无意义

## E. L3 · 构建 / 发布 / 文档（30 条，不进 fork）

`329a598d3c` ARM64/sm80 出包流水线 · `3489da7b3f` base 脚本 buildx 前置检查 · `4775a768eb` ACR 搬运流水线 ·
`c976021983` base 支持隔离网 · `a07e5c89f6` cn-bases 境内源 · `9c6a40bfd6` apt 装 pip ·
`b48b6ce208` wheelhouse · `a43d417fbc` runtime-cn 索引 ENV · `bec8ac5a4f` runtime-cn wheelhouse ·
`cf7b31857f` uv 锁争用 · `ba4dccb2cf` EP kernels 可关闭（sm80 默认不编）· `2e1cc42e3d` 烘 ray ·
`22e83e6654` JIT 缓存挂 NFS · `29619d68d5` 烘 mooncake+nixl · `eef2b15773` mooncake `--no-deps` ·
`d1ac86a116` CUDA 12 运行时 · `50129bc61f` cu12 路径解析 · `37007ae1db` 构建期不 import mooncake ·
`a077035ad0` 构建超时 120 分钟 · `44683d8ca2` app 层 pip 走官方 PyPI · `77a79363a0` offline/mirror 构建参数 ·
`28b23142e5` mkindex 打印路径 · `96684c34ce` .gitignore 忽略内部文档 ·
`207a9c5e53` A100 多节点实录 · `af5f0ae085` 更正 hairpin 结论 · `21449ea294` 补性能实测 ·
`4dcd5d0732` MiniMax-M3.1 A100 runbook · `6bd0b07116` 见 C ·
`8c802b7b16`* 等 3 条仅测试/文档收尾（重放时归入所在主题）

---

---

## F. 现网实测（2026-12-01，gpustack API + 节点 /proc 双向核对）

### F1. 现网后端只有一个

| 项 | 值 |
| --- | --- |
| backend_version | `rep-backport-parity2-custom`（模型 81 / 62 / 86 全部） |
| 镜像 | `swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-20261109-2250-c995959d` |
| 镜像 ID | `73eaf3406304`，构建于 2026-11-09 22:50，容器已运行 13 天 |
| 对应 commit | `c995959dd8`（**在我们的 `master` 上**），`master` 比它只多 2 条 docs |

> 关键：现网跑的是 **master 谱系**，不是 `minimax-m31-a100`。后者相对现网只多 5 条（见 F5）。
> 现网相对 fork 的真实差异是 **176 个非 merge 提交（含 merge 186）**，不是本分支的 108。

现网差异按区域（`backport/master..c995959d`）：

| 区域 | 条数 |
| --- | --- |
| deepseek_v4.x | 33 |
| docs | 29 |
| docker / CI | 26 |
| 其它共享代码 | 24 |
| tests | 22 |
| minimax_m3 | 17 |
| qwen4_exp | 10 |
| mooncake / KV | 10 |
| glm5next | 3 |
| rust | 2 |

### F2. 在跑的模型（replicas > 0）与节点

| 模型 | id | 副本 | 节点 |
| --- | --- | --- | --- |
| `deepseek-v4-1-flash` | 81 | 4 | 0002 / 0017 / 0018 / 0021 |
| `qwen3.8-flash-fp8` | 62 | 3 | 0012 / 0029 / 0034 |
| `minimax-m3.1-flash` | 86 | 1 | 0001 |

`glm-5.3-flash-w4a16`(73) / `-w4a16-mtp`(75) 均为 **0 副本**（已下线）；`glm-5.3-flash-w4a8`(85) 跑在
Ascend 910B（`910b-glm53-kda-custom`），与本仓镜像无关。→ **glm5next 那 3 条目前无现网流量**。

### F3. 模型 81（V4.1）现网实参（API 与 `/proc/<pid>/cmdline` 一致）

TP8×**PP3**（`VLLM_PP_LAYER_PARTITION=8,12,20`）、1M ctx、fp8 KV、**DSpark k=5**、
`MooncakeStoreConnector` + `host_staging=1GB` + `kv_load_failure_policy=recompute`、
`--swa-bounded-replay`、`--long-prefill-token-threshold=8192`。
env：`VLLM_STARTUP_WARMUP_TOKENS=131072`、`VLLM_REASONING_OUTPUT_AS_REASONING_CONTENT=1`、
`VLLM_INDEXER_QUERY_SHARD=1`、`VLLM_UNREPLICATE_ATTN_GEMMS=1`、`VLLM_MAX_STOP_STRINGS=64`、
`VLLM_PREFIX_CACHE_RETENTION_INTERVAL=32768`、`VLLM_MOONCAKE_LOAD_RECV_THREADS=16`。

### F4. 模型 62（Qwen3.8）/ 86（M3.1）现网实参

- 62：TP2×PP4 + `--enable-expert-parallel`、block 256、`--prefix-match-unit=16`、MTP k=3、
  `--chat-template .../chat_template_effort_fixed.jinja`（**effort 语义直接进模板**）、`VLLM_PLE_CPU_OFFLOAD=1`
- 86：TP4×PP4、`--moe-backend=marlin`、fp8 KV、`max_cudagraph_capture_size=32`、MooncakeStore + `cache_prefix=minimax-m31`

### F5. 代码是否在现网（分支视角）

`minimax-m31-a100` 的 108 条**全部已进入现网**（内容层面）。

> ⚠️ 更正：早先按 `--is-ancestor` 判断「有 5 条未上线」是错的。分支与 master 之间是**不同 SHA 的等价补丁**，
> 必须用 patch-id 比对。实测这 5 条在生产侧都有等价提交：

| 分支提交 | 生产侧等价 | 说明 |
| --- | --- | --- |
| `fa283ccdb3` 字面哨兵 400 修复 | `f842989922` | patch-id 相同（`2ffdd0d4…`），`e5fd83b1d9` 记录了 sentinel-fix 镜像已全量上线 |
| `6bd0b07116` rust `ChatMessage::Custom` | `961396034c` | patch-id 相同 |
| `77a79363a0` / `28b23142e5` / `4dcd5d0732` | 同 SHA | 本来就在 master 上 |

### F6. 其它实测发现

1. 所有节点的 `mooncake_client` sidecar 仍是 **10-30 的 `c14d2fbf` 镜像**，与主镜像（11-09）版本不一致。
2. 文档与现网的三处偏差：V4.1 已是 PP3（文档写 PP2）、DSpark k=5（文档写 3）、副本 4（快照写 6）。
3. 镜像 tag 与 commit 一一对应（`arm64-sm80-<时间>-<commit前8位>`），可直接从 tag 反查代码。

### F7. 结论：决定项修正（第二版）

| 决定项 | 修正 |
| --- | --- |
| minimax_m3 相关 → 按「可能作废」处理 | **保留**：现网 M3.1 与 V4.1/Qwen 同为 parity2 镜像，代码就是 master 那 17 条 |
| `VLLM_STARTUP_WARMUP_TOKENS` → 「可选特性」 | **必留**：模型 81 现网 env 实测存在 |
| dsv41 三条 → 「A100 适配」 | **协议正确性**：现网走 `deepseek_v41` tokenizer/parser + effort 模板 |
| `484ec4e7ce`(#55309) → DROP | **功能保留，实现可换 fork 版**（Qwen3.8 现网 PLE 卸载在用） |
| glm5next 3 条 | 现网无流量（73/75 已下线），可降级为 L3/实验，不必占 L2 |
| ~~新增 P0：400 修复未上线~~ | **已证伪**：该修复以 `f842989922` 已在现网镜像内（patch-id 相同） |

## G. 生产基线清点（以现网镜像 `c995959d` 为口径）

### G1. 口径

现网镜像 = `arm64-sm80-20261109-2250-c995959d`；相对 fork（`backport/master`）有
**176 个非 merge 提交**（含 merge 186），其中 **11 条 patch-id 已被 fork 包含**。
这才是「我们真正要维护的差异」；此前按分支算的 108 条是它的子集。

### G2. 主题分布（按关键词归类，存在交叉，仅用于排序工作量）

| 主题 | 条数 | 归属建议 |
| --- | --- | --- |
| docs（含 merge-plan / rollout / parity report） | 37 | L3，不进 fork |
| docker / CI（ARM64 出包、隔离网、wheelhouse、csrc overlay） | 27 | L3，不进 fork |
| deepseek_v4.1（replay / SWA / Engram / Ampere combine） | 25 | **L2**，A100 40G 核心资产 |
| sm80 / A100 内核（fp8 KV、多步草稿、fp8e4nv、persistent_topk） | 20 | **L2** |
| vendor-api-parity（三模型对齐官方接口语义） | 18 | **回流候选**（与显卡无关，属协议层） |
| minimax_m3（M3.1 移植 + sm80 LUT 解码） | 17 | **L2**（其中 9 条是文档） |
| qwen4_exp（PLE 卸载、QSA fp8 KV） | 17 | **L2** |
| mooncake / KV 传输（host staging、dummy store） | 12 | **L2**（内部部署物，不进 fork） |
| glm5next（W4A8 sm80） | 6 | 现网无副本 → 降级为实验层 |
| sampler / MRV2 / 结构化输出 | 4 | 混合：`9b7d582bd1`(#60767) 等属通用正确性 → 回流 |

### G3. 11 条已被 fork 包含（可直接丢）

`0358c5c789`（#57508 MiMo fp8 qkv 切分）、`67a296e67e`（#55884 cutlass FP8 is_supported）、
`33588f6742`（#57454 NaN 候选块）、`879c08c4ff`（#59166 DSpark 图填充 top-k）、
`366e0d779b`（#59105 bonus KV slot）、`a6832034f4`（#56682 Engram dummy init）、
`a254e6667b`、`df16b6c9bd`（采样 split top-p 两个 bug）、
`f697a3d4b6`（#59945 QSA head_dim）、`9246b0a21a`（#58489 pinned PLE prefetch）、
`554d686087`（#58961 QSA key views 释放 profiling KV）

### G4. 需要拍板（3 个）

1. **vendor-api-parity 18 条**是否整体回流 fork？这是现网最大的一块「与显卡无关」的差异，
   回流后我们和 fork 的差异会一次性少 18 条，但要按 fork 的代码风格重整（`sampling_policy.py` 已在 fork 里存在）。
2. **glm5next 6 条**：现网 73/75 已下线、85 在 Ascend 上跑别的镜像 → 降级为实验分支还是继续留在 L2？
3. **mooncake 12 条**：属内部部署物（dummy store / host staging），确定不进 fork 的话就固定为 L3。

---

## 需要你拍板的 4 件事

1. **minimax_m3 那 8 条**（D4 / B 组）：fork 11/27 已重做该目录（142 文件差异、3.6 万行），先做一次真实比对再决定保留哪些。要不要我先出这张比对表？
2. **`5674b790ea` 启动预热**（C 组）：算通用特性回流 fork，还是只内部用？
3. **`62a782a15d` / `b5558c8f71` / `5132bea899`**：dsv41 的渲染/编码对齐，是「A100 适配」还是「协议正确性」（后者可回流）？
4. **`484ec4e7ce`（#55309 PLE 残差融合）**：fork 已有同名提交，是否直接计入 DROP？

## 下一步（第 1 步）

清工作区：当前 5 个文件未提交（`.gitignore`、`tests/models/deepseek_v32/test_sequence_parallel.py`、
`vllm/models/deepseek_v32/{amd,nvidia}/model.py`、`vllm/models/dots3_note/nvidia/model.py`），
先确认它们是「要留的改动」还是「实验残留」，再决定 stash / 提交 / 丢弃。

---

## H. 阶段 1 进度：Mooncake 回流（2/3 完成）

**已完成（待提交 PR 到 fork）**：`docs/deployment/patches/0001-mooncake-host-staging.patch`

| 项 | 内容 |
| --- | --- |
| 目标分支 | `backport/master`（fork 自己的开发分支） |
| 来源 | 我们的 `7235babcb5` + `987587122a` 两条合并为一条干净补丁 |
| 改动 | 新增 `mooncake_store/host_staging.py`；`store_service.py` 在 `put`/`get` 里分流；`worker.py` 解析配置并在 store setup 后建池；新增单测 |
| 规模 | 4 文件 +409/−5 |
| 验证 | 13 个单测通过；`ruff check` / `ruff format` 干净；worker 模块导入 + 配置解析冒烟通过 |
| 默认行为 | 关闭。只有显式 `host_staging: true` 才启用，失败自动回落零拷贝路径 |

设计取舍：原实现把 pool 穿过两个传输线程、改三处调用点；fork 已有 `MooncakeStoreService`
作为 I/O 接缝，所以补丁只在 service 内分流，改动面更小、也更容易被 fork 接受。

**第二条（已完成）**：`docs/deployment/patches/0002-mooncake-add-dummy-store-mode-for-a-node-local-clien.patch`

| 项 | 内容 |
| --- | --- |
| 来源 | `c48697c20a` + `67a01b09f8` + `c14d2fbf9c` 合并 |
| 改动 | `vllm/distributed/mooncake_store.py` 增加 dummy 模式（配置 + 校验 + env 展开 + `setup_dummy` 重试）；`host_staging.py` 支持 `from_mem_pool`；`worker.py` 跳过设备注册、dummy 模式强制要求 host staging |
| 现网证据 | 三个模型的 `MOONCAKE_CONFIG_PATH` 全部是 `"mode": "dummy"`，`client_server_address="${VLLM_HOST_IP}:50052"`，`dummy_mem_pool_size/local_buffer_size=1GB`，`dummy_connect_timeout_s=300` |
| 验证 | 新增 8 个单测；连同 fork 既有 mooncake 测试共 **532 passed**；ruff 干净；干净 fork 树上两条补丁顺序应用后 21 个单测通过 |

**刻意未包含**：
- HiSparse host-resident KV 区域在 dummy 模式下直接 `NotImplementedError`（现网未使用该形态），避免静默注册客户端映射不了的 buffer。
- `kv_load_failure_policy` —— fork 已经自己实现，无需带。

**验证方式**（dev 集群，非生产）：镜像里用 `--kv-transfer-config` 的
`kv_connector_extra_config` 加 `{"host_staging": true, "host_staging_bytes": "1GB"}`，
对比开/关的 KV save/load 正确性与 `save_put`/`load_get` 时延。

---

## I. 阶段 2 进度：vendor API profiles 回流（输入侧完成）

**已完成**：`docs/deployment/patches/0003-frontend-vendor-API-profiles-for-request-gate-templa.patch`

| 项 | 内容 |
| --- | --- |
| 来源 | 18 条 parity 提交的输入侧（gate / template args / sampling 三个阶段） |
| 新文件 | `vllm/entrypoints/openai/chat_completion/sampling_policy.py`（845 行，四个模型族的 profile 表） |
| 改动 | `envs.py` 加两个开关；`protocol.py` 加 wrap validator、state 派生、`resolved_template_kwargs()` 重构、`to_sampling_params(sampling_policy=…)`；`serving.py` 激活 profile 并注入 |
| 规模 | 5 文件 +1781/−23 |
| 验证 | 移植的 100 个表驱动用例全通过；连同既有协议测试 126 passed / 1 skipped；ruff 干净 |
| 行为开关 | `VLLM_VENDOR_API_PROFILE=0` 只关 gate+template（保留采样语义）；`VLLM_VENDOR_SAMPLING_POLICY=0` 关采样语义 |

移植时的两处适配（与我们的实现不同）：
1. fork 把模板 kwargs 内联在 `build_chat_params()` 里，补丁抽出 `resolved_template_kwargs()` 作为单一来源，采样阶段复用同一份结果；
2. fork 的 `to_sampling_params` 是表驱动的，补丁在采样表算出后再按 profile 覆写 `temperature/top_p/top_k/min_p/repetition_penalty/presence/frequency/penalty`。

**第四条（已完成）**：`docs/deployment/patches/0004-frontend-vendor-API-profile-output-stage.patch`

| 项 | 内容 |
| --- | --- |
| 来源 | 18 条 parity 提交的输出侧 |
| 改动 | `tool_calls_utils.resolve_finish_reason` 增加 `profiled` / `legacy_functions`；`stream_processor.py` 增加 profile 输出规则（前导空行、答案预算计数、`take_abort_request()`）；`serving.py` 流式 abort + 非流式聚合 DELTA 并 abort；`protocol.py` 答案预算时切 `RequestOutputKind.DELTA` |
| 规模 | 5 文件 +426/−5，新增 11 个单测 |
| 验证 | 116 passed / 1 skipped（含既有 `test_stream_processor.py` 未改动仍全绿）；干净 fork 树四条补丁顺序应用后 137 passed / 1 skipped |
| 兼容性 | `ChatStreamStep` 保持二元组契约不变，abort 用一次性 `take_abort_request()` 信号，不改既有调用方 |

移植时的结构性适配：fork 的流式输出已拆成 `ChatStreamProcessor` + `message_assembly` +
`resolve_finish_reason`，所以答案预算的 token 计数放在 processor 内（用既有的
`count_reasoning_tokens` 反推内容 token，不新增 parser API），abort 由 serving 层执行；
非流式则把 `result_generator` 的 DELTA 流自行聚合（含 prompt_logprobs 与 routed_experts 等
附加字段的还原），否则只会拿到最后一个 chunk。
