> 注：本文件写出后 review 发现 retention env 不被识别、warmup 被 Mooncake 缓存跳过。本文相关结论已由
> [review-r2-followup-20261227.md](review-r2-followup-20261227.md) 修正，请以后续文件为准。

# Ling 3.3 第二轮 review 配置升级记录（2026-12-27）

## 镜像与推送

- 已 push `f561ccaa53..6fddb83eb5` 到 `origin/port/v0.35.0-a100`；HEAD
  `6fddb83eb5351f7614548e0478b78cc7c34fdace`。
- GitHub Actions run `51966619327` success；release
  `arm64-sm80-v035-20261226-1515-6fddb83e`。
- immutable image:
  `crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-backport:arm64-sm80-v035-20261226-1515-6fddb83e`
  ；digest `sha256:6bb150a6452b2ac67bd49b0b5e2ce304fc8db106cef163dc9d10e921e609131e`。
- 72/72 可达 llm 节点 `docker pull` 校验得到同一 digest。
- 新 backend version：`v035-ling33-20261226-1515-custom`，挂在 vLLM backends 1/20/21 上。
- 代码仍为 f561 的内容 + 1 MiB 预算 A100 测试 + 文档；**没有** 128 MiB 代码封顶
  （review 后已撤回），内存只靠 env；重建镜像只为带上 `b2cc509c1a` 的 DeepSeek
  V3.2 FP8 guard。

## 应用后的 model 176

- `backend_version=v035-ling33-20261226-1515-custom`
- 新增 `--long-prefill-token-threshold=2048`、
  `--long-prefill-token-threshold-adaptive`
- `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`
- `TRITON_CACHE_DIR=/var/lib/gpustack/cache/triton`
- `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=32768`
- Mooncake **保留**：`--kv-transfer-config` 还是 `MooncakeStoreConnector` / `kv_both` /
  `kv_load_failure_policy=recompute`；额外对齐 Qwen 的 `lookup_async=true`,
  `lookup_prefetch_limit=8`, `lookup_prefetch_ttl_s=60`；`save_decode_cache` 仍为 true，
  `VLLM_MOONCAKE_LOAD_RECV_THREADS=16` 不变。
- `gpu_memory_utilization` 在首轮验证后从 0.92 降到 0.90（见下）。
- 当前实例 **2596**：head `newapi-A100-0027`，subordinate
  `newapi-A100-0004`,`newapi-A100-0019`,`newapi-A100-0013`,
  `gpucheck-1-0005`,`gpucheck-1-0004`；`ready_replicas=1`。
- 实例 2596 是换节点重启（之前 2595 的头是 0038，另换了两台 subordinate），
  也是验证缓存分发的重启。

## 测试数据（A100 线上，单副本；所有数字均在 prompt 带新随机 salt 时测得）

第一轮（0.92，新镜像后的初始实例 2595）：

- 第一条新 1M：prompt 1,021,971，**TTF 276.11 s**。它不是稳态 prefill 慢：日志显示
  首次 1M 触发了未覆盖的 Triton JIT（`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`,
  `store_cache_checkpoints_kernel`, `kda_gate_fwd_kernel` 等）。因此这条不能作为性能验收。
- 随即第二条新 salt 1M：prompt 982,421，TTF 108.34 s，needle 871256 正确。
- 2×约 1M 同发：prompt 1,008,714 / 1,008,812；TTF 228.63 / 206.33 s；两个 needle 都正确。
- 1M + 45s 后短请求：短请求 8.71 s（升级前 64.59 s），长请求 TTF 112.86 s，needle 正确。
- PP5 `memory.free`：1M 前 3049 MiB；1M 后 233 MiB。**不达 1 GiB 验收线**，按 review
  的 fallback 降到 `gpu_memory_utilization=0.90`，并做一次换节点重启。

第二轮（0.90，实例 2596，换节点重启）：

- 实例创建 `00:11:09`，head Engine 日志 `00:24:54` 已启动，`ready` 在 `00:26:33` 前；
  约 **13–15 min**（上一轮 2595 从 23:31:12 到 23:53:39 是约 **22.5 min**）。
- 首次新 salt 1M：prompt 1,020,636，TTF **114.15 s**，needle 614829 正确。
  （没有第一轮那条 276s 的长 JIT，因为重启前已把新编译的 kernel 加入分发种子。）
- 2×约 1M 同发：prompt 1,006,199 / 1,006,170；TTF **189.89 / 226.04 s**；两个 needle
  都正确。
- 1M + 45s 短请求：短请求 **8.31 s**`content=OK`，1M TTF **112.26 s**，needle 492817 正确。
- PP5 `memory.free`：1M 前 3863 MiB；单条 1M 后 2401 MiB；2×1M 后 2399 MiB；混跑后 2399 MiB。
  验收线 ≥1 GiB 满足。
- Mooncake 命中：重启后重放之前保存过的 1M prompt（982,421 tokens），
  `TTF 6.51 s` / total 6.64 s，needle 871256 正确；启动 warmup 也显示外部命中 99.2%。
  这说明换节点重启后能做真实 prefix 加载，且加载结果正确（不再只是“查了多少、命中 0”）。
  但这是一次相同 prompt 的复用，不是新 prompt 的冷 prefill 收益。

结论：long-prefill+adaptive、128MiB env、TRITON cache 本地卷、0.90 显存回退已成功上线；
mix 短请求从 64.59s 降到 8.3s，PP5 余量满足 ≥1GiB。稳态 1M TTF 仍约 114s（未回到
77s），Mooncake 的 32768 retention / async / prefetch 未显著改善 1M TTF；没有把
`save_decode_cache` 关掉。若还要追 77s，下一轮可 A/B `save_decode_cache=false`，但
这属于下一步，不在本次已应用配置里。

## Triton 缓存分发

- 当前六节点 union（含 1M JIT 新 shape）**197 MiB / 4,162 files**；NFS 暂存
  `/root/Models/_gpustack/triton_seed_ling33_20261227.tar`。
- 已把旧 98MiB union 和新 200MiB union 解压到 12 个候选节点（6 当前+6 空闲）的**本地**
  GPUStack 数据卷 `cache/triton`。运行时不写 NFS，只挂载本地卷。
- 换节点重启后仍有 3 条 startup warmup JIT warning（`_store_qsa_rows_kernel`,
  `_csa_mqa_prefill_kernel`, `_fill_num_accepted_kernel`），所以不是 100% 全命中；
  但启动从 22.5 min 降到约 13–15 min，且首条 1M 不再出现 276s 的全量 JIT。

## 回滚

- 修改前 state 备份：`m:/root/ling33_r2_pre_backup_20261226.json`（本地也留）。
- 旧 backend version：`v035-ling33-20261226-custom`；旧 image
  `...:arm64-sm80-v035-20261226-1119-92021469`（旧 config 里没有上述新增参数）。
- 本次未改 route/model 名称，没有扩展副本；仍是 1 replica。
