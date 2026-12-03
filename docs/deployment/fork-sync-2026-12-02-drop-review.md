# fork 跟新 Phase 0b：23 条 DROP 候选的逐条复核（2026-12-02）

口径：不默认丢。逐条与 fork 对应提交做**行级**比对（路径归一化 `deepseek_v4_1/` → `deepseek_v41/`），
并检查我们独有的符号/测试是否在 fork tip 存在。

## 结论

| 结论 | 条数 | 说明 |
| --- | --- | --- |
| DROP | 20 | 与 fork 内容逐行相同（或被 fork 的超集覆盖），采用 fork 版 |
| REPLAY | 3 | 我们独有内容（空查询守卫、测试增强），必须移植到 fork 新布局 |

**因此 Phase 0 的 REPLAY 总数从 82 调整为 85 条**；DROP 从 23 缩减为 20 条。

## 逐条明细

| # | 我们的提交 | 主题 | fork 对应 | 结论 | 依据 |
| --- | --- | --- | --- | --- | --- |
| 1 | `a6832034f4` | Avoid repeated dummy initialization and random CPU Engra | `e7a3963339` | **DROP** | 逐行相同（仅包名重命名） |
| 2 | `67a296e67e` | [BugFix] Fix is_supported of cutlass FP8 linear (selecte | `2bdbbc8080` | **DROP** | 逐行相同；A100 cutlass FP8 is_supported 修复，fork 已含 |
| 3 | `33588f6742` | Preserve NaN-scored candidate block indices (#57454) | `64563d0ec4` | **DROP** | 逐行相同 |
| 4 | `c76885f60e` | Reuse the decode topk ragged metadata across layers (#57 | 1596fa5f88 | **DROP** | 仅 import 写法不同（重命名所致），语义相同 |
| 5 | `7e69a04f49` | [GLM5.3 Perf] Size the GLM-5 sparse indexer decode works | `36fa72d2d0` | **REPLAY** | 分支：fork 按新布局重写了 sizing（含 max_pool_len），但我们的 `topk_lens` 空查询守卫只在我们这边 → 与 b3f83c7a7f 合并重放 |
| 6 | `b3f83c7a7f` | [Perf][Attention] Reduce GLM sparse MLA preparation over | `a369a7becc` | **REPLAY** | 只有我们有 `needs_empty_query_guard` / `empty_rows` mask（fork tip 无该符号）→ 必须移植到 fork 新布局 |
| 7 | `484ec4e7ce` | cherry-pick: 融合 PLE 残差与 QSA 输出门(vllm#55309) | `3f55ad2f07` | **DROP** | 逐行相同（PLE+QSA 融合） |
| 8 | `0358c5c789` | cherry-pick: 修复 MiMo 融合 fp8 qkv_proj 的 TP 切分(vllm#57508) | `211e252d0b` | **DROP** | 逐行相同（MiMo fp8 qkv_proj TP 切分） |
| 9 | `9246b0a21a` | [Bugfix][Qwen4Exp] Keep pinned PLE prefetch ids out of t | `48d8880d09` | **DROP** | 逐行相同 |
| 10 | `e05f594fd6` | [GLM5.3 Perf] Optimize glm 5.3 metadata op, 1.6~4.8x ker | `c88f4824ff` | **DROP** | fork 版是新重构（build_mapping 内联、cu_seqlens_q 缓冲），我们的旧 API 写法无独有特性 |
| 11 | `554d686087` | [Bugfix][Qwen4Exp] Release the profiling KV cache held b | `a2be4d3cc7` | **DROP** | 逐行相同 |
| 12 | `2ffd6890c6` | feat(spec-decode): 融合多步草稿 decode(vllm#57443,适配本仓) | `8bdd8d847d` | **DROP** | fork 版是超集（含 update_draft_decode_metadata、positions 缓冲与更多测试），`draft_is_prefilling` fork 也有 |
| 13 | `24f8e391e4` | Avoid runtime recompiles of _ring_slot_mapping_kernel (# | `30f5c01d4e` | **DROP** | 逐行相同 |
| 14 | `366e0d779b` | Reserve the bonus KV slot for fill-in DSpark (#59105) | `877ddcc456` | **DROP** | 逐行相同（DSpark bonus KV slot） |
| 15 | `3379a4cca1` | Keep the compressor ring out of the null block (#58560) | `49e0f47978` | **DROP** | 逐行相同 |
| 16 | `f697a3d4b6` | [Bugfix][Qwen4Exp] Derive the QSA head_dim from the unsh | `d9503dc503` | **DROP** | 逐行相同 |
| 17 | `879c08c4ff` | Fix DSpark graph-padding handling in the DeepSeek-V4.1 M | `ad8d39cbab` | **DROP** | 逐行相同（DSpark graph padding） |
| 18 | `a254e6667b` | [Bugfix][Sampler] Carry the boundary tie count across bl | `ce49c47cbb` | **DROP** | 逐行相同（split top-k 边界 tie） |
| 19 | `9b7d582bd1` | [Bugfix][V1] Null sliding-window block-table entries bel | `e1f3141647` | **REPLAY** | 实现可由 fork 版替代，但我们的 +268 行测试（data_ptr 复用、边界填充断言）fork 没有 → 移植测试增强 |
| 20 | `df16b6c9bd` | [Bugfix][Sampler] Fix split top-p masking every token fo | `852989f580` | **DROP** | 逐行相同（split top-p 大 logits） |
| 21 | `9aca80914f` | [Bugfix][DSv4.1] Seed the -1 sentinel in the prefill spa | `9bd5c2a058` | **DROP** | 逐行相同 |
| 22 | `e89bb7b747` | minimax_m3: port fused kernel to upstream (nvfp4 insert, | —（fork csrc 已有） | **DROP** | fork tip 自带 `csrc/fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu`，含 NVFP4 KV store；我们是把它移植到 `libtorch_stable/` 的本地布局。移植 minimax 模型代码时核对 op 名与参数 |
| 23 | `fa919c5d4c` | csrc(persistent_topk): sync the CTA around radix barrier | `3090266d88` | **DROP** | 逐行相同（persistent_topk CTA 同步） |

## 复核发现的两类必须保留项

1. **空查询守卫**（`b3f83c7a7f` + `7e69a04f49` 的 `topk_lens` 部分）：
   `needs_empty_query_guard = need_to_return_lse_for_decode or dcp_world_size > 1`，
   把 `topk_indices == -1` 的空行输出 mask 成 0。**fork tip 全仓无此符号**，丢了会在 DCP/local 选择为空时出 NaN。
2. **block-table 测试增强**（`9b7d582bd1`）：验证 view 复用同一 `data_ptr`、窗口以下填充为 0、
   `num_reqs` 之后清零。fork 的实现可采，但这批断言要带过去，否则回归无人守。

## SM80 相关项的处理

- `67a296e67e`（cutlass FP8 `is_supported`，A100 上会被误选）→ fork 已有逐行相同修复，随底座继承，**不丢**。
- fork 的 SM80 工作（`#66497` DSv4.1 A100、`triton_attn`/`triton_mla_sparse` fp8 KV <SM89、`minimax_m3` fp8 KV、
  `DSA` kernel <SM89 等）都在 fork tip，重放到 fork 底座上即自动获得；我们不另做实现。

## 待人工确认（Phase 2 执行时逐条核）

- `e89bb7b747`：fork 的 minimax kernel op 名/参数是否与我们 `_custom_ops.py` 的调用一致（移植模型代码时一并核对）。
- `7e69a04f49` 与 `b3f83c7a7f`：重放时要落在 fork 的新布局（`glm5next/{amd,nvidia,common}` + `v1/attention/backends/mla`）。
