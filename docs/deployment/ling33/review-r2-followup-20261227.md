# 第二轮 review 后续修正与再次升级（2026-12-27）

上一份 `review-r2-rollout-20261227.md` 中有两项已确认不成立，以本文件为准：

1. `VLLM_PREFIX_CACHE_RETENTION_INTERVAL` 不是 vLLM 已识别的 env；“32768 生效”的说法错了。
   启动日志有 `Unknown vLLM environment variable detected`，实际值仍为 0。
2. 第一次启动 warmup 命中了 Mooncake（99.2%），没有真正跑满 prefill，导致该编译的内核留给
   第一个真实请求。virgin 实例首条 1M 的 276s 主要应归因于这里。不能把“32768 / async
   没带来 1M 改善”当结论——32768 当时还没有生效。

同时修正性能/质量对比口径：

- 接入 Mooncake 前，约 95 万 token 的 1M prefill TTF 是 77.3s，折到 102 万约 83s，是官网
  的约 1.4×，并没有 2×。现在约 102 万 TTF ~114s，多出的约 30s 出现在接 Mooncake 之后，
  不能全归为硬件/官方优化。
- 之前“1300 token 长回答约 6.1s vs 39.8s（6.5×）”是在 thinking 开启下比的：
  1300 token 里约850个是思考内容。该题不能标“关闭 thinking”。去掉首 token 后，官网
  约241 tok/s，我们约33 tok/s，约 **7.3×** 差距；短回答官网约57–115 tok/s，也快2–3×。
- 首 token 的比较对我们有利：我们走内网，官网走公网。每档只有一组样本，只能看量级。
- `temperature=0` 仍不稳定（最新有效配置上 4/4 仍不同），能力部分仍只能说“小样本全对，
  不能证明能力相同”。

## 本次代码修复

- `vllm/entrypoints/launchers/api_server/entry.py` 的 startup warmup：
  `SamplingParams(max_tokens=2, ignore_eos=True, skip_reading_prefix_cache=True)`。
  - 修复前 warmup 命中外部的固定随机 prompt 缓存时，`prefill` 直接跳过；
  - 修复后真实跑满 131072 token，`max_tokens=2` + `ignore_eos` 还覆盖一次 decode。
  - 已更新 `tests/entrypoints/launchers/api_server/test_startup_warmup.py`。
- `vllm/entrypoints/openai/chat_completion/protocol.py`：顶层 `enable_thinking`（官网 API
  写法）在未显式给 `chat_template_kwargs.enable_thinking` 时映射到模板 kwarg；nested
  kwarg 仍然优先。`reasoning_effort="none"` 原有映射不变。补了两个单测；22 passed。
- 代码提交 `6ec8c8a28a` 已 push。
- 新镜像 tag `arm64-sm80-v035-20261226-2212-6ec8c8a2`，digest
  `sha256:490222b52b1897689239f8899be3f4c693df856d324f4f24c4452ccdcae1f75d`；
  Actions run `52016248607` success；72/72 节点 pull 到同一 digest。
- 新 backend version：`v035-ling33-20261226-2212-custom`。

## 本次配置修复

在 model 176 上：

- **删除**无效 env `VLLM_PREFIX_CACHE_RETENTION_INTERVAL`；
- **添加启动参数** `--prefix-cache-retention-interval=32768`；
- 其余沿用：long-prefill 2048 + adaptive、`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`、
  `TRITON_CACHE_DIR=/var/lib/gpustack/cache/triton`、`gpu_memory_utilization=0.90`、
  Mooncake 保留（`save_decode_cache=true`、32768 以外 extra 不变、async/prefetch8/ttl60）。
- 启动日志 non-default args 已显示 `'prefix_cache_retention_interval': 32768`，
  `Unknown vLLM environment variable` 警告已消失。

当前实例 **2597**：head `newapi-A100-0004`，subordinate `newapi-A100-0027`,
`newapi-A100-0019`, `gpucheck-1-0004`, `newapi-A100-0013`, `gpucheck-1-0005`；
2026-12-27 06:25:00 创建，06:34:46 前 ready（约 **9m46s**），`ready_replicas=1`。

## 实测（有效 32768 + 新 warmup + 新 thinking 兼容）

### 启动 warmup

- `06:33:58 Startup warmup: prefilling 131072 random tokens`
- `06:34:11 Startup warmup finished in 12.9s`
- 期间日志 hash JIT warnings 8 条，包含 decode 的 `_post_update_kernel`,
  `_scatter_num_accepted_kernel`, `postprocess_mamba_fused_kernel`。
- `External prefix cache hit rate: 0.0%`，不再出现之前 99.2% 命中导致只跑 2.3s 的情况。
- 仍有一条 `kda_gate_fwd_kernel` 在第一条 1M 请求（06:36:57）才编译；第二条没有再新增。
  即 warmup 已显著补齐但没有覆盖所有真实 1M shape。下一轮可把 warmup 长度/形状覆盖继续补。

### 1M TTF（新 salt，needle 均正确）

- 第1条 prompt 948,765，TTF **103.13s**，TTL 103.26s，needle 704821 正确；
  该条仍触发 `kda_gate_fwd_kernel` 一次。
- 第2条 prompt 952,882，TTF **103.78s**，needle 286541 正确；无新 JIT warning。
- 对比：修 retention 前有效0.90下1M（prompt 1,020,636）TTF 114.15s；折算到约95万约106s。
  32768 真正生效后约103s，改善约3%，但**没有回到**接 Mooncake 前的77.3s。
- 这一段保存量：1M 后 KV Transfer metrics `save_put_count=72`,
  `save_put_total_bytes=426,424,320`（此前日志是GB级，具体同窗口口径未对齐）。
- PP5（`gpucheck-1-0005`）`memory.free`：请求前 2449 MiB，请求后 2447 MiB，仍 ≥1GiB。
- `temperature=0` 最新配置上重跑 4 次仍是 **4/4 不同**，未受影响。
- 下一候选才是 `save_decode_cache=false`（Mooncake 保留），需要进一步 A/B；这次未改。

### 顶层 thinking 开关（新镜像上的实测）

对“1+1等于几？只回答2。”，`max_tokens=96`，4 种写法各 3 次：

| 写法 | reasoning_tokens | content |
|---|---:|---|
| 顶层 `enable_thinking=false` | 0/0/0 | 2 |
| `chat_template_kwargs.enable_thinking=false` | 0/0/0 | 2 |
| `reasoning_effort=none` | 0/0/0 | 2 |
| 顶层 true + nested false（nested 优先） | 0/0/0 | 2 |

修前 top-level false 4 次仍分别有 5/55/45/49 个 reasoning tokens；thinking 对象
`{"type":"disabled"}` 仍不是该分支支持的官方3.3写法（未改）。**思考只有开/关两档**；
`reasoning_effort` 的 low/medium/high 在 Ling 模板都等价于开，没有分段档位。

## 仍待做

- GSM8K / IFEval / 工具调用，同一套题同时测官方和自建；每题多跑几次。
- Mooncake 额外 ~26s 的独立 A/B（先 `save_decode_cache=false`，保留 Mooncake）。
- DSpark 草稿模型（官方已提供）需要在测试实例验证；不能直接加，要先重切 PP 层腾显存。
- 第二副本等上述 1M 有效配置通过后再上，避免双份写共享池。
