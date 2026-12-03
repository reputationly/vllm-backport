# fork 跟新 Phase 0：自有提交 triage 清单（2026-12-02）

对比基准：`origin/master`（9724c99ecb）vs `backport/master`（d23f1e12bd）。
我们独有 **180** 条非 merge 提交（另含 10 条 merge），落后 fork 5313 条。

## 0. 结论

| 判定 | 条数 | 处理 |
| --- | --- | --- |
| REPLAY | 85 | 重放到 fork tip（含 0b 复核后从 DROP 收回的 3 条），按主题分组 |
| DROP | 20 | 直接丢（已逐行复核，见 fork-sync-2026-12-02-drop-review.md） |
| REGEN | 30 | docker/CI，按新底座重写，不重放 |
| LOCAL | 45 | 纯文档，随重放重新生成或丢弃 |

重放后我们相对 fork tip 的真实自有提交量 ≈ **85 条**（REPLAY），
另有 75 条文档/构建类需要重新生成。

## 1. 需要重放的（按主题分组，建议按此顺序）

### replay（10 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-10-21 | `fa3f6306e1` | fix(dsv41): SWA 索引 kernel 的 warmup/decode 调用补 replay_start | 1 |
| 2026-10-21 | `b71626d358` | fix(dsv41): SWA bounded replay 跳过自带窗口的 KV load | 2 |
| 2026-10-21 | `dd44903243` | test(dsv41): 补齐 WP5 的 replay_start / 组合布局 / SWA 可见性用例 | 4 |
| 2026-10-21 | `a87a76c455` | perf(dsv41): decoder replay 进 CUDA graph，并在 PIECEWISE 图中 trim | 10 |
| 2026-10-21 | `ce8a3497ce` | fix(dsv41): decoder replay 时保留 routed-experts 需要的全部行 | 1 |
| 2026-10-21 | `5d5926ed69` | feat(dsv41): decoder 侧 replay batch 接线（WP6 主体） | 5 |
| 2026-10-21 | `c818c2388d` | feat(dsv41): decoder replay 的层执行器（WP6 第一步） | 2 |
| 2026-10-21 | `3a7dd07933` | feat(dsv41): encoder 侧 SWA bounded replay | 20 |
| 2026-10-21 | `e3113e28ff` | test(dsv41): Torch/Triton combine 等价性与 replay 下界 | 1 |
| 2026-10-21 | `f565294ffe` | perf(dsv41): Ampere prefill 改用共享 Triton combine，并加回 replay 下界 | 2 |

### engram（2 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-10-20 | `3b1a58ff2d` | fix(dsv41): Engram 查找 kernel 形状无关网格并纳入启动 warmup | 3 |
| 2026-10-20 | `a3775d9164` | fix(dsv41): PP 段首层是 Engram 层时漏注入 | 2 |

### dsv41（10 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-10-10 | `afa7bc06e3` | fix(dsv41): 流水并行下转发 DSpark 辅助隐藏状态 | 1 |
| 2026-10-17 | `62a782a15d` | fix(dsv41): reasoning_effort 别名映射对齐官方 50/75/100 | 10 |
| 2026-10-20 | `38ceac6de7` | test(dsv41): 修正 fused_indexer_q 单测的 cutedsl 门控 | 1 |
| 2026-10-21 | `b5558c8f71` | fix(dsv41): warm the prefill combine kernel and split prompts on whitespace | 4 |
| 2026-10-21 | `3836653fac` | fix(dsv41): 返工 B1/B2/B3/B5 + 格式/类型修正 | 10 |
| 2026-10-21 | `4c5a2eba07` | test(dsv41): 增加 topk ragged 复用自检开关 | 2 |
| 2026-10-21 | `c16c79a98c` | test(dsv41): fake model_state 补 capture_inner_cudagraphs | 1 |
| 2026-10-21 | `ee841094e9` | style(dsv41): ruff 修正（未定义常量、行宽、setattr） | 4 |
| 2026-10-21 | `9b95d40f66` | perf(dsv41): 长 prompt 分段并行编码 + 片段级缓存 | 3 |
| 2026-10-21 | `5132bea899` | fix(dsv41): 编码器/渲染器对齐 1017 参考实现 | 17 |

### deepseek（1 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-09-27 | `109e740146` | fix(sm80): deepseek_v32 内核的 fp8e4nv 转换改用软件编码器 | 1 |

### vendor（15 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-11-07 | `d25aaf552f` | fix(chat): follow each vendor's hosted sampling semantics in thinking mode | 5 |
| 2026-11-08 | `843f9aaece` | feat(vendor-api-parity): WP5b part 2 - abort when the answer budget is spent | 1 |
| 2026-11-08 | `94de1804cf` | fix(vendor-api-parity): read thinking_budget from model_extra (not a pydantic field) | 1 |
| 2026-11-08 | `46aa21e7e9` | feat(vendor-api-parity): WP5b part 1 - Qwen max_tokens caps the answer only | 1 |
| 2026-11-08 | `716da9be8b` | fix(vendor-api-parity): Qwen accepts top_p=0 like the hosted API | 1 |
| 2026-11-08 | `a71b361a0e` | fix(vendor-api-parity): _require_range accepts high_open (Qwen temperature [0,2)) | 1 |
| 2026-11-08 | `1820bf0f10` | feat(vendor-api-parity): B2 strip the Qwen blank line, B3 report tool_calls for named tool | 1 |
| 2026-11-08 | `be133fd8d5` | wip: vendor api profile gate (WP1) | 4 |
| 2026-11-09 | `46aa2374bc` | fix(vendor-api-parity): gate the synthetic terminal chunk on having a profile | 1 |
| 2026-11-09 | `07ab39b2e2` | fix(vendor-api-parity): MiniMax honours tool_choice=none, rejects reasoning_split=false | 2 |
| 2026-11-09 | `5538610b20` | fix(vendor-api-parity): stop forcing reasoning_effort=none on DeepSeek | 1 |
| 2026-11-09 | `bb0e33ba30` | fix(vendor-api-parity): accept top_p=0 on MiniMax | 2 |
| 2026-11-09 | `0863a48ed4` | fix(vendor-api-parity): accept stream_options without stream, serve legacy functions on Qw | 6 |
| 2026-11-09 | `bd9dd8aa59` | fix(vendor-api-parity): count answer tokens by id, always close the stream | 4 |
| 2026-11-09 | `86acd5b532` | feat(vendor-api-parity): WP5b part 2 for non-streaming + closing plan | 3 |

### mooncake（8 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-10-21 | `a9e9614abb` | style(test): ruff format Mooncake key 布局单测 | 1 |
| 2026-10-21 | `4f5779d2c7` | fix(dsv41): MooncakeStore 只处理 prefix-cacheable 组（WP5 硬前置） | 6 |
| 2026-10-21 | `9a0ecc4539` | fix(dsv41): Mooncake Store 使用 EAGLE replay 边界保留 SWA tail | 4 |
| 2026-10-23 | `987587122a` | mooncake: fix host staging wiring and cudaMemcpy binding | 2 |
| 2026-10-23 | `7235babcb5` | mooncake: add opt-in host staging for KV transfers | 2 |
| 2026-10-29 | `c48697c20a` | mooncake: add dummy store mode (node-local mooncake_client) | 1 |
| 2026-10-30 | `c14d2fbf9c` | mooncake: expand env vars in dummy client_server_address | 2 |
| 2026-10-30 | `67a01b09f8` | mooncake: retry setup_dummy() while the node-local client starts | 1 |

### minimax（7 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-11-01 | `aa80f1ca99` | minimax_m3: attention_config.minimax_m3_indexer_cp + sm80-safe init | 2 |
| 2026-11-01 | `9dc8a5d50d` | minimax_m3: fix fp8-KV test decode shape and scale reference | 1 |
| 2026-11-01 | `35d77d9201` | minimax_m3: ruff format sm80 fp8 follow-ups | 2 |
| 2026-11-01 | `35228e6169` | minimax_m3: LUT-decode e4m3fn KV bytes on pre-SM89 Triton | 3 |
| 2026-11-01 | `c04ac0d8c1` | minimax_m3: model-local shims for the fork's older shared APIs | 5 |
| 2026-11-01 | `90cb874da5` | minimax_m3: add shared symbols the M3.1 model consumes | 7 |
| 2026-11-01 | `42b08c310a` | minimax_m3: import upstream model files at e0d00e4b8e verbatim | 102 |

### qwen（4 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-09-19 | `6b5d4f4f85` | fix(qwen4-exp): PLE CPU 卸载在 sm80 上可用 —— 按 uint8 视图做 gather | 1 |
| 2026-09-21 | `6dbf6e8874` | perf(qwen4-exp): fp8 QSA 改用位移展开 e4m3,并让子类退出 FA 的 dtype 闸门 | 3 |
| 2026-09-21 | `3646a4c773` | fix(qwen4-exp): fp8 QSA 按 dtype 字符串判定 —— vLLM 把 fp8 KV 存成 uint8 | 2 |
| 2026-09-21 | `987b527190` | feat(qwen4-exp): QSA 支持 fp8 KV —— 在 kernel 内用整数位运算展开 e4m3 | 2 |

### glm（2 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-10-24 | `64a4568154` | glm5next: run QuaRot W4A8 checkpoints on sm80 | 3 |
| 2026-10-25 | `c3d9b403d9` | glm5next: enable W4A8 int8 activations automatically and support MTP R1/R4 | 6 |

### fp8（2 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-09-30 | `4e36c50637` | fix(triton-sparse): 稀疏 MLA 的 fp8 KV 保持 uint8,不交给 wrapper 重解释 | 2 |
| 2026-11-01 | `7f0d8ed06f` | modelopt: route NVFP4 packed experts of MXFP8 checkpoints to CT W4A4 | 5 |

### sm80（1 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-09-28 | `1352453634` | feat(triton-sparse): SM80 支持 per-tensor fp8 KV cache | 4 |

### a100（1 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-09-28 | `557c850d06` | feat(triton-sparse): A100 后端补齐融合多步草稿 decode 支持 | 1 |

### other（19 条）

| 日期 | 提交 | 主题 | 文件数 |
| --- | --- | --- | --- |
| 2026-09-14 | `9a883818b0` | fix(dsv4): 无 trio 的注意力层把全量 hidden_states 喂给了被分片的 GEMM | 1 |
| 2026-09-14 | `ee6c2262bf` | feat(entrypoints): 可选以 reasoning_content 输出思维链 | 4 |
| 2026-09-17 | `96684c34ce` | chore: 忽略内部运营文档 —— 本仓是公开 fork | 1 |
| 2026-09-17 | `c6db3eb44b` | fix(pp): 视觉变体在 PP>1 下起不来 —— 非首段的 input_ids 被无条件丢掉 | 4 |
| 2026-09-19 | `5610486f59` | fix(kv-cache): PP 下空 KV 组不再为别的 stage 的层建张量 | 2 |
| 2026-09-25 | `c5353fb361` | [Bugfix][Structured Output][Spec Decode] PP 微批次下推迟批的草稿被别的批覆盖，bonus token 用过期掩码采样后被语法拒绝 | 9 |
| 2026-09-26 | `9ff92ea0ab` | skip qlnorm calculation for MHA | 5 |
| 2026-09-26 | `5674b790ea` | API 服务启动时可选预热一次长预填充(VLLM_STARTUP_WARMUP_TOKENS) | 2 |
| 2026-09-26 | `151389f8b0` | 索引器查询分片:把 MIN_SHARD_TOKENS 从 2048 降到 1024 | 1 |
| 2026-09-26 | `d53605d297` | MiMo-V2 MTP 用满 checkpoint 的全部 MTP 层,并按非链式喂隐藏状态 | 2 |
| 2026-09-27 | `716c47d333` | kv_cache_utils: don't allocate other PP stages' layers of an empty uniform group | 1 |
| 2026-09-28 | `566e84afba` | fix(triton-sparse): XPUMLASparseMetadata 补 prefill=None 字段 | 1 |
| 2026-10-25 | `78d6feef06` | marlin_moe: log int8 activation quantization | 1 |
| 2026-10-30 | `eb3b5e80c8` | serve: prefer X-Oneapi-Request-Id for the request id | 3 |
| 2026-11-01 | `05690e1235` | aiter_ops: port upstream fused_qknorm_idxrqknorm gate + runner | 1 |
| 2026-11-02 | `961396034c` | fix(rust): drop ChatMessage::Custom arm missing from the fork enum | 1 |
| 2026-11-02 | `6bd0b07116` | fix(rust): drop ChatMessage::Custom arm missing from the fork enum | 1 |
| 2026-11-02 | `12ed760d60` | mrope: index kernel rows by explicit stride; drop contiguous() copies | 1 |
| 2026-11-08 | `75be65e604` | fix: read ACTIVE_PROFILE through the module | 2 |

## 2. 直接丢弃的（23 条初判 → 逐条复核后 20 条丢、3 条收回为 REPLAY）

> 逐条复核见 `fork-sync-2026-12-02-drop-review.md`：其中 `b3f83c7a7f`、`7e69a04f49`、`9b7d582bd1` 撤回为 REPLAY（我们独有的空查询守卫与测试增强）。

| 日期 | 提交 | 主题 | 依据 |
| --- | --- | --- | --- |
| 2026-09-13 | `a6832034f4` | Avoid repeated dummy initialization and random CPU Engram fills (#56682) | 引用的上游 PR ['56682'] 已在 fork tip 历史中 |
| 2026-09-16 | `67a296e67e` | [BugFix] Fix is_supported of cutlass FP8 linear (selected and fails on A100) (#5 | 引用的上游 PR ['55884'] 已在 fork tip 历史中 |
| 2026-09-17 | `33588f6742` | Preserve NaN-scored candidate block indices (#57454) | 引用的上游 PR ['57454'] 已在 fork tip 历史中 |
| 2026-09-19 | `c76885f60e` | Reuse the decode topk ragged metadata across layers (#57434) | 引用的上游 PR ['57434'] 已在 fork tip 历史中 |
| 2026-09-19 | `7e69a04f49` | [GLM5.3 Perf] Size the GLM-5 sparse indexer decode workspace, 3072 MiB GPU memor | 引用的上游 PR ['57701'] 已在 fork tip 历史中 |
| 2026-09-21 | `b3f83c7a7f` | [Perf][Attention] Reduce GLM sparse MLA preparation overhead (#57458) | 引用的上游 PR ['57458'] 已在 fork tip 历史中 |
| 2026-09-21 | `484ec4e7ce` | cherry-pick: 融合 PLE 残差与 QSA 输出门(vllm#55309) | 引用的上游 PR ['55309'] 已在 fork tip 历史中 |
| 2026-09-23 | `0358c5c789` | cherry-pick: 修复 MiMo 融合 fp8 qkv_proj 的 TP 切分(vllm#57508) | 引用的上游 PR ['57508'] 已在 fork tip 历史中 |
| 2026-09-24 | `9246b0a21a` | [Bugfix][Qwen4Exp] Keep pinned PLE prefetch ids out of the CUDA graph pool (#584 | 引用的上游 PR ['58489'] 已在 fork tip 历史中 |
| 2026-09-25 | `e05f594fd6` | [GLM5.3 Perf] Optimize glm 5.3 metadata op, 1.6~4.8x kernel level performance im | 引用的上游 PR ['58450'] 已在 fork tip 历史中 |
| 2026-09-28 | `554d686087` | [Bugfix][Qwen4Exp] Release the profiling KV cache held by QSA key views (#58961) | 引用的上游 PR ['58961'] 已在 fork tip 历史中 |
| 2026-09-28 | `2ffd6890c6` | feat(spec-decode): 融合多步草稿 decode(vllm#57443,适配本仓) | 引用的上游 PR ['57443'] 已在 fork tip 历史中 |
| 2026-09-29 | `24f8e391e4` | Avoid runtime recompiles of _ring_slot_mapping_kernel (#59119) | 引用的上游 PR ['59119'] 已在 fork tip 历史中 |
| 2026-10-05 | `366e0d779b` | Reserve the bonus KV slot for fill-in DSpark (#59105) | 引用的上游 PR ['59105'] 已在 fork tip 历史中 |
| 2026-10-05 | `3379a4cca1` | Keep the compressor ring out of the null block (#58560) | 引用的上游 PR ['58560'] 已在 fork tip 历史中 |
| 2026-10-07 | `f697a3d4b6` | [Bugfix][Qwen4Exp] Derive the QSA head_dim from the unsharded head count (#59945 | 引用的上游 PR ['59945'] 已在 fork tip 历史中 |
| 2026-10-14 | `879c08c4ff` | Fix DSpark graph-padding handling in the DeepSeek-V4.1 MoE fused top-k (#59166) | 引用的上游 PR ['59166'] 已在 fork tip 历史中 |
| 2026-10-17 | `a254e6667b` | [Bugfix][Sampler] Carry the boundary tie count across blocks in the split top-p  | 引用的上游 PR ['62046'] 已在 fork tip 历史中 |
| 2026-10-19 | `9b7d582bd1` | [Bugfix][V1] Null sliding-window block-table entries below the window (#60767) | 引用的上游 PR ['60767'] 已在 fork tip 历史中 |
| 2026-10-19 | `df16b6c9bd` | [Bugfix][Sampler] Fix split top-p masking every token for huge logits (thinking_ | 引用的上游 PR ['58231'] 已在 fork tip 历史中 |
| 2026-10-23 | `9aca80914f` | [Bugfix][DSv4.1] Seed the -1 sentinel in the prefill sparse index workspace (#60 | 引用的上游 PR ['60613'] 已在 fork tip 历史中 |
| 2026-11-01 | `e89bb7b747` | minimax_m3: port fused kernel to upstream (nvfp4 insert, write_qkv, dspark) | csrc 改动：需确认 fork 是否已有等价 kernel |
| 2026-11-07 | `fa919c5d4c` | csrc(persistent_topk): sync the CTA around radix barrier arrivals (#63475) | csrc 改动：需确认 fork 是否已有等价 kernel |

## 3. 需按新底座重写的构建/CI（30 条）

docker/、.github/ 相关；不逐条重放，按 fork tip 的 Dockerfile 与 workflow 重新生成。

## 4. 纯文档（45 条）

丢之即可；其中 `docs/deployment/` 下的验证报告与 handoff 需要在重放完成后按新事实重写。

## 5. Phase 2 执行顺序与验收门

按「依赖少 → 依赖多」排序，每步独立可编译/可验证：

| # | 主题 | 条数 | 关键风险 | 验收门 |
| --- | --- | --- | --- | --- |
| 1 | `replay` + `swa` + `engram`（dsv41 WP5/WP6） | 22 | 触及 scheduler、cuda graph、层执行器，fork 侧已被 #63956 重构 | 单测 + dsv41 起服务 smoke |
| 2 | `vendor`（输入侧 + 输出侧） | 15 | 已完成补丁 0003/0004 并在 fork 线真机验证 | 31 + 37 项契约 + 5 项流式基线 |
| 3 | `mooncake`（host staging + dummy） | 8 | 已完成补丁 0001/0002；fork 线镜像未含 Mooncake 包，需补装 | host staging 开/关 A/B |
| 4 | 模型侧修正（dsv41 10 / minimax 7 / qwen 4 / glm 2 / deepseek 1） | 24 | 与 fork 的 SM80 工作重叠，逐条确认后再决定要不要 | 对应模型 smoke + 对拍 |
| 5 | `other`（PP / KV / 结构化输出 / 请求头等） | 19 | 零散但都是真 bug 修复 | 单测 + 对应模型 smoke |

硬性规则（本轮教训）：

1. worktree 隔离，一次只跑一个构建，先 `BUILD_TARGET=base` 再全量；
2. 补丁**逐条** `git apply`，不可批量；
3. 不整文件 cherry-pick（`scheduler.py` 与上游差 1254 行）；
4. csrc 变化才重建 base，用 `base_commit` 守卫判定；
5. 每组重放后更新本表的「已完成」状态，并记录现网对照结果。

## 6. 复现方式

```bash
# 生成本清单
git log --no-merges -p --format='commit %H' backport/master..origin/master | git patch-id --stable
git log backport/master --no-merges --format='%h' --grep "#<PR>" -F   # 判断上游 PR 是否已在 fork
```

判定口径：`patch-id` 相同 → DROP；引用的上游 PR 已在 fork 历史 → DROP；纯文档 → LOCAL；
`docker/`、`.github/` → REGEN；其余纯 Python → REPLAY。
