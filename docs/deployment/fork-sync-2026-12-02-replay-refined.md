# fork 跟新 Phase 0c：85 条重放项的实测复核（2026-12-02）

方法：对每条提交，取它新增的实质代码行（去空白、去 import/括号等琐碎行），
投影到 fork tip 的对应文件（路径归一 `deepseek_v4_1/`→`deepseek_v41/`），
统计「这些行有多少已经在 fork 里」，再对低比例项检查目标文件是否仍存在于 fork。

> 触发原因：group-1 dry-run 只有 2/24 能打上，且报错显示 fork 已存在同名 replay 测试文件，说明按提交信息判重不可靠。

## 分桶结果

| 桶 | 含义 | 条数 | 处理 |
| --- | --- | --- | --- |
| A | 新增行 ≥80% 已在 fork | 15 | DROP，采 fork 版 |
| B | 30–80% 重叠 | 11 | 行级合并：只补 fork 缺的那部分 |
| C | <30% 且目标文件都在 fork | 28 | 直接重放（补丁可能少量冲突） |
| D | <30% 且部分文件被 fork 重构 | 18 | 按 fork 新布局重写 |
| E | <30% 且目标文件不在 fork | 10 | 我们的自研特性（vendor/mooncake 等），按新布局新建，复用补丁 0001–0004 |

## A：已在 fork，丢弃（15 条）

| 日期 | 提交 | 主题 | 重合度 |
| --- | --- | --- | --- |
| 2026-09-14 | `9a883818b0` | fix(dsv4): 无 trio 的注意力层把全量 hidden_states 喂给了被分片的 GEMM | 100% |
| 2026-09-26 | `9ff92ea0ab` | skip qlnorm calculation for MHA | 86% |
| 2026-10-20 | `a3775d9164` | fix(dsv41): PP 段首层是 Engram 层时漏注入 | 92% |
| 2026-10-21 | `fa3f6306e1` | fix(dsv41): SWA 索引 kernel 的 warmup/decode 调用补 replay_start | 100% |
| 2026-10-21 | `b71626d358` | fix(dsv41): SWA bounded replay 跳过自带窗口的 KV load | 94% |
| 2026-10-21 | `dd44903243` | test(dsv41): 补齐 WP5 的 replay_start / 组合布局 / SWA 可见性用例 | 84% |
| 2026-10-21 | `a87a76c455` | perf(dsv41): decoder replay 进 CUDA graph，并在 PIECEWISE 图中 trim | 86% |
| 2026-10-21 | `3a7dd07933` | feat(dsv41): encoder 侧 SWA bounded replay | 87% |
| 2026-10-21 | `5132bea899` | fix(dsv41): 编码器/渲染器对齐 1017 参考实现 | 97% |
| 2026-11-01 | `aa80f1ca99` | minimax_m3: attention_config.minimax_m3_indexer_cp + sm80-safe | 100% |
| 2026-11-01 | `05690e1235` | aiter_ops: port upstream fused_qknorm_idxrqknorm gate + runner | 96% |
| 2026-11-01 | `35d77d9201` | minimax_m3: ruff format sm80 fp8 follow-ups | 94% |
| 2026-11-01 | `7f0d8ed06f` | modelopt: route NVFP4 packed experts of MXFP8 checkpoints to C | 93% |
| 2026-11-01 | `42b08c310a` | minimax_m3: import upstream model files at e0d00e4b8e verbatim | 95% |
| 2026-11-02 | `12ed760d60` | mrope: index kernel rows by explicit stride; drop contiguous() | 100% |

## B：部分重叠，行级合并（11 条）

| 日期 | 提交 | 主题 | 重合度 |
| --- | --- | --- | --- |
| 2026-09-26 | `d53605d297` | MiMo-V2 MTP 用满 checkpoint 的全部 MTP 层,并按非链式喂隐藏状态 | 30% |
| 2026-10-17 | `62a782a15d` | fix(dsv41): reasoning_effort 别名映射对齐官方 50/75/100 | 48% |
| 2026-10-20 | `38ceac6de7` | test(dsv41): 修正 fused_indexer_q 单测的 cutedsl 门控 | 50% |
| 2026-10-21 | `4c5a2eba07` | test(dsv41): 增加 topk ragged 复用自检开关 | 45% |
| 2026-10-21 | `c16c79a98c` | test(dsv41): fake model_state 补 capture_inner_cudagraphs | 50% |
| 2026-10-21 | `5d5926ed69` | feat(dsv41): decoder 侧 replay batch 接线（WP6 主体） | 80% |
| 2026-10-21 | `c818c2388d` | feat(dsv41): decoder replay 的层执行器（WP6 第一步） | 65% |
| 2026-10-30 | `c14d2fbf9c` | mooncake: expand env vars in dummy client_server_address | 39% |
| 2026-11-01 | `9dc8a5d50d` | minimax_m3: fix fp8-KV test decode shape and scale reference | 47% |
| 2026-11-01 | `c04ac0d8c1` | minimax_m3: model-local shims for the fork's older shared APIs | 44% |
| 2026-11-01 | `90cb874da5` | minimax_m3: add shared symbols the M3.1 model consumes | 64% |

## C：直接重放（28 条）

| 日期 | 提交 | 主题 | 重合度 |
| --- | --- | --- | --- |
| 2026-09-17 | `96684c34ce` | chore: 忽略内部运营文档 —— 本仓是公开 fork | 0% |
| 2026-09-17 | `c6db3eb44b` | fix(pp): 视觉变体在 PP>1 下起不来 —— 非首段的 input_ids 被无条件丢掉 | 0% |
| 2026-09-19 | `6b5d4f4f85` | fix(qwen4-exp): PLE CPU 卸载在 sm80 上可用 —— 按 uint8 视图做 gather | 0% |
| 2026-09-19 | `5610486f59` | fix(kv-cache): PP 下空 KV 组不再为别的 stage 的层建张量 | 0% |
| 2026-09-21 | `6dbf6e8874` | perf(qwen4-exp): fp8 QSA 改用位移展开 e4m3,并让子类退出 FA 的 dtype 闸门 | 23% |
| 2026-09-21 | `3646a4c773` | fix(qwen4-exp): fp8 QSA 按 dtype 字符串判定 —— vLLM 把 fp8 KV 存成 uint | 7% |
| 2026-09-21 | `987b527190` | feat(qwen4-exp): QSA 支持 fp8 KV —— 在 kernel 内用整数位运算展开 e4m3 | 14% |
| 2026-09-26 | `5674b790ea` | API 服务启动时可选预热一次长预填充(VLLM_STARTUP_WARMUP_TOKENS) | 4% |
| 2026-09-26 | `151389f8b0` | 索引器查询分片:把 MIN_SHARD_TOKENS 从 2048 降到 1024 | 0% |
| 2026-09-27 | `716c47d333` | kv_cache_utils: don't allocate other PP stages' layers of an e | 0% |
| 2026-09-27 | `109e740146` | fix(sm80): deepseek_v32 内核的 fp8e4nv 转换改用软件编码器 | 0% |
| 2026-09-28 | `1352453634` | feat(triton-sparse): SM80 支持 per-tensor fp8 KV cache | 27% |
| 2026-09-28 | `557c850d06` | feat(triton-sparse): A100 后端补齐融合多步草稿 decode 支持 | 0% |
| 2026-09-28 | `566e84afba` | fix(triton-sparse): XPUMLASparseMetadata 补 prefill=None 字段 | 0% |
| 2026-09-30 | `4e36c50637` | fix(triton-sparse): 稀疏 MLA 的 fp8 KV 保持 uint8,不交给 wrapper 重解释 | 0% |
| 2026-10-10 | `afa7bc06e3` | fix(dsv41): 流水并行下转发 DSpark 辅助隐藏状态 | 25% |
| 2026-10-21 | `ce8a3497ce` | fix(dsv41): decoder replay 时保留 routed-experts 需要的全部行 | — |
| 2026-10-21 | `f565294ffe` | perf(dsv41): Ampere prefill 改用共享 Triton combine，并加回 replay 下界 | 27% |
| 2026-10-25 | `78d6feef06` | marlin_moe: log int8 activation quantization | 0% |
| 2026-11-01 | `35228e6169` | minimax_m3: LUT-decode e4m3fn KV bytes on pre-SM89 Triton | 17% |
| 2026-11-02 | `961396034c` | fix(rust): drop ChatMessage::Custom arm missing from the fork  | 0% |
| 2026-11-02 | `6bd0b07116` | fix(rust): drop ChatMessage::Custom arm missing from the fork  | 0% |
| 2026-11-08 | `843f9aaece` | feat(vendor-api-parity): WP5b part 2 - abort when the answer b | 0% |
| 2026-11-08 | `94de1804cf` | fix(vendor-api-parity): read thinking_budget from model_extra  | 0% |
| 2026-11-08 | `46aa21e7e9` | feat(vendor-api-parity): WP5b part 1 - Qwen max_tokens caps th | 0% |
| 2026-11-08 | `1820bf0f10` | feat(vendor-api-parity): B2 strip the Qwen blank line, B3 repo | 15% |
| 2026-11-09 | `46aa2374bc` | fix(vendor-api-parity): gate the synthetic terminal chunk on h | 0% |
| 2026-11-09 | `5538610b20` | fix(vendor-api-parity): stop forcing reasoning_effort=none on  | 0% |

## D：按新布局重写（18 条）

| 日期 | 提交 | 主题 | 重合度 |
| --- | --- | --- | --- |
| 2026-09-14 | `ee6c2262bf` | feat(entrypoints): 可选以 reasoning_content 输出思维链 | 0% |
| 2026-09-25 | `c5353fb361` | [Bugfix][Structured Output][Spec Decode] PP 微批次下推迟批的草稿被别的批覆盖，b | 6% |
| 2026-10-20 | `3b1a58ff2d` | fix(dsv41): Engram 查找 kernel 形状无关网格并纳入启动 warmup | 0% |
| 2026-10-21 | `b5558c8f71` | fix(dsv41): warm the prefill combine kernel and split prompts  | 1% |
| 2026-10-21 | `3836653fac` | fix(dsv41): 返工 B1/B2/B3/B5 + 格式/类型修正 | 4% |
| 2026-10-21 | `4f5779d2c7` | fix(dsv41): MooncakeStore 只处理 prefix-cacheable 组（WP5 硬前置） | 27% |
| 2026-10-21 | `9a0ecc4539` | fix(dsv41): Mooncake Store 使用 EAGLE replay 边界保留 SWA tail | 29% |
| 2026-10-21 | `ee841094e9` | style(dsv41): ruff 修正（未定义常量、行宽、setattr） | 12% |
| 2026-10-21 | `9b95d40f66` | perf(dsv41): 长 prompt 分段并行编码 + 片段级缓存 | 0% |
| 2026-10-24 | `64a4568154` | glm5next: run QuaRot W4A8 checkpoints on sm80 | 1% |
| 2026-10-25 | `c3d9b403d9` | glm5next: enable W4A8 int8 activations automatically and suppo | 8% |
| 2026-10-30 | `eb3b5e80c8` | serve: prefer X-Oneapi-Request-Id for the request id | 6% |
| 2026-11-07 | `d25aaf552f` | fix(chat): follow each vendor's hosted sampling semantics in t | 1% |
| 2026-11-08 | `75be65e604` | fix: read ACTIVE_PROFILE through the module | 0% |
| 2026-11-08 | `be133fd8d5` | wip: vendor api profile gate (WP1) | 1% |
| 2026-11-09 | `0863a48ed4` | fix(vendor-api-parity): accept stream_options without stream,  | 0% |
| 2026-11-09 | `bd9dd8aa59` | fix(vendor-api-parity): count answer tokens by id, always clos | 4% |
| 2026-11-09 | `86acd5b532` | feat(vendor-api-parity): WP5b part 2 for non-streaming + closi | 6% |

## E：自研特性，重新落地（10 条）

| 日期 | 提交 | 主题 | 重合度 |
| --- | --- | --- | --- |
| 2026-10-21 | `a9e9614abb` | style(test): ruff format Mooncake key 布局单测 | 0% |
| 2026-10-21 | `e3113e28ff` | test(dsv41): Torch/Triton combine 等价性与 replay 下界 | 0% |
| 2026-10-23 | `987587122a` | mooncake: fix host staging wiring and cudaMemcpy binding | 0% |
| 2026-10-23 | `7235babcb5` | mooncake: add opt-in host staging for KV transfers | 0% |
| 2026-10-29 | `c48697c20a` | mooncake: add dummy store mode (node-local mooncake_client) | 0% |
| 2026-10-30 | `67a01b09f8` | mooncake: retry setup_dummy() while the node-local client star | 0% |
| 2026-11-08 | `716da9be8b` | fix(vendor-api-parity): Qwen accepts top_p=0 like the hosted A | 0% |
| 2026-11-08 | `a71b361a0e` | fix(vendor-api-parity): _require_range accepts high_open (Qwen | 0% |
| 2026-11-09 | `07ab39b2e2` | fix(vendor-api-parity): MiniMax honours tool_choice=none, reje | 0% |
| 2026-11-09 | `bb0e33ba30` | fix(vendor-api-parity): accept top_p=0 on MiniMax | 0% |

## 执行顺序（Phase 2）

1. 先做 **C（28 条）**：文件齐全、冲突最小，能最快验证重放流程与底座。
2. 再做 **B（11 条）**：逐条对比只补差值。
3. 然后 **E（10 条）**：vendor-api-parity 与 mooncake 已有成形补丁 0001–0004，直接按新布局重做并复用已通过的验证。
4. 最后 **D（18 条）**：需要读 fork 新布局再重写，工作量最大。
5. **A（15 条）** 不做。

每组完成后的验收门：目标模块单测 → 起服务 smoke → 记录到本文件。
