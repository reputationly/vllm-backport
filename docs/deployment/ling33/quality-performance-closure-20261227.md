# Ling 3.3 A100 quality/performance validation — current conclusion (2026-12-27)

This is the consolidated, reviewable state of the plan in
`quality-performance-plan-20261227.md`.  Production was never stopped for the
experiments below; model176 is on image `490222b52b18`, backend
`v035-ling33-20261226-2212-custom`, **1 replica ready**.

## 1. Done: save_decode_cache=false A/B (Mooncake retained)

Only `save_decode_cache` was switched to false on one instance; Mooncake stayed
enabled. Prompt 931,218 -> TTF 101.13s, needle at 315,271 correct; equal-length
baseline ~101.2s. No gain; PP5 free memory stayed ~2449 MiB. Reverted to true.
See `evidence/ling33_r3_savefalse_single1m.json` and plan §R1/R2.

## 2. Done: startup warmup and cache distribution

- Warmup with 131,072 tokens used a chunk length that is a multiple of 16, so it
  did not cover the final non-multiple chunk of a real 1M prompt.  The
  `kda_gate_fwd_kernel` compiled on the first real request.
- With `VLLM_STARTUP_WARMUP_TOKENS=131071` (15*8192+8191) and the code change
  `SamplingParams(max_tokens=2, ignore_eos=True, skip_reading_prefix_cache=True)`,
  warmup 12.9s and a fresh 935,615-token request: **no new JIT**, TTF 103.25s,
  needle 407,125 correct.
- Triton cache seeded to all 12 candidate nodes (local persistent volumes, not
  NFS runtime sharing); union 4163 files / 197 MiB, seed at
  `/root/Models/_gpustack/triton_seed_ling33_20261227_r3.tar`.
  Evidence: `evidence/ling33_r3_warmuptail_single1m.json`.

## 3. Done: same-question quality evaluation (official API key was used and removed)

Conditions both sides: same fixed data, temp=0, top-level `enable_thinking=false`,
0 reasoning tokens, identical per-question prompt_tokens.

| Set | self-hosted | official |
|---|---:|---:|
| GSM8K 100 | 98/100 | 97/100 |
| IFEval 50 prompt-level | 78% (39/50) | 86% (43/50) |
| IFEval 50 instruction-level | 84.72% | 90.28% |
| Tool calls 10 | 10/10 | 10/10 |

GSM8K both miss 119 and 1042; official's 1024-token run also misses 623 and its
768 run instead misses 1105 (temp0 run-to-run variation).  One sample only —
not a stable capability ranking.  Full raw/scored results and
`comparison_20261227.md` are under `eval/results/`.
Official evaluation was ~6–8x faster per request in these tests.

## 4. Continued investigation: temperature=0 first-token logits drift

- Confirmed on short prompts: same input, temp0, unique cache salts, logprobs
  for the first token still differ; seed does not help.  Microbenchmarks of
  NCCL allreduce, BF16/FP16/FP32 matmul, Marlin FP8 linear, KDA, sparse MLA
  attention and common MoE shapes were bitwise deterministic.  Root cause is
  **not located**.
- `VLLM_BATCH_INVARIANT=1` cannot be used with this deployment: the current FP8
  block-quantized MoE explicitly rejects MARLIN (kernel not batch invariant).
  Switching to TRITON linear/MoE fails because Triton FP8 MoE does not support
  the current block quantization scheme.  A separate "prefix caching off" test
  did not reach ready (distributed-init failure), so it provides no evidence.
  Evidence: `evidence/determinism_batch_invariant_attempt_20261227.txt`.
- Residual risk: identical requests can return different first-token
  probabilities/answers at temperature 0.  Not suitable for strict
  reproducibility until an upstream batch-invariant FP8 MoE kernel exists.

## 5. DSpark feasibility: tested, **not currently deployable on A100 PP6**

Weights downloaded.  Built image `arm64-sm80-v035-20261227-0050-a208cc43`
(commit a208cc4361) with the missing Ling PP aux-hidden-state flag.  A flat
adapter config makes vLLM choose `LingV3ForCausalLMDSparkMLA` /
`LingDSparkSpeculatorConfig`; PP aux relay (layers 55/63/71) passes startup.
The test then fails on PP5:

```text
RuntimeError: LingV3ForCausalLMDSparkMLA needs the target input embedding,
but it is unavailable on this PP stage
```

The target input embedding lives only on PP0 and there is no cross-PP embedding
share/load path.  No acceptance-length or throughput numbers were obtained; no
DSpark production traffic.  Test image was not applied to model176.  Evidence:
`evidence/dspark_attempt_result_20261227.txt` and `dspark_vllm_config_adapter_20261227.json`.

## 6. Second replica: decision = do not add now

Evidence at decision time (2026-12-27):

- Single replica has `max_num_seqs=8`; metrics during all our eval traffic
  showed `num_requests_running=0`, `num_requests_waiting=0` at idle and log
  samples never showed waiting >0 (max running 4).  219 requests completed since
  this instance started, almost all from our evaluations — no production queue
  pressure evidence.
- A second replica would consume the six free nodes; it improves aggregate
  throughput/availability **but not single-request 1M TTF**, does not fix the
  quality gap (IFEval) or determinism, and DSpark is not viable.
- Keep one production replica and the six free nodes as capacity reserve.  Add
  a wrapper/alert and revisit when `Waiting>0` is sustained, queue latency grows,
  or an explicit availability requirement needs failover.  This decision is
  reversible.

## 7. Current state / evidence

- Production: model176 `ling-3.3-flash`, `ready_replicas=1`, no Mooncake config
  changes in this plan; health checked after every experiment.
- Plan details: `quality-performance-plan-20261227.md`.
- Eval sets, runners and raw/scored official + self results:
  `eval/README.md`, `eval/results/comparison_20261227.md`.
- Key commits: `1621e56938` (plan + savefalse A/B), `a208cc4361` (PP aux-relay
  flag), `ae8cc341d6` (DSpark evidence), `cdca8a5e4f` (determinism evidence),
  `3580c83dc9` (this closure).

## 2026-12-27 用户 review 后的更正与 DSpark 重启验证

两条更正（以本节为准）：

1. **“自建能力比官方低”不成立**：用户重跑了 4 轮 IFEval（50题/轮，共200条，
   未改线上配置），自建通过题数 **43,43,43,41**；加上原来自建38，自建5轮平均83%，
   官方单次43（86%）差约1.4题；没有“官方通过、自建5次全错”的题。原来78%是5次最低。
   样本仍小，准确说法是“没有发现能力差距”，要下确定结论需完整541题、每边≥3轮。
   评分器的语言检测未固定种子，同回答重打分会差约1题，建议固定种子。
2. **DSpark 不需要跨PP embedding**：用仓库已有
   `spec_decode_needs_target_embed(vllm_config)`（DS4.1/Qwen3等相同实现），让最后
   PP stage 自己创建并加载 target input embedding 即可。已在
   `BailingMoeV3Model.word_embeddings` 加该条件（commit `a2a9f3feeb`）并新增
   首/中/尾 PP stage 单测；此前“缺跨PP embedding共享路径”的结论作废。

### DSpark 重启结果（只到步骤2/门槛）

- build：`arm64-sm80-v035-20261227-0247-a2a9f3fe`，
  digest `sha256:d5ca685cb3585191ed28de49b0d73e77a888597d793f6817805393cbc204ef13`，
  workflow 52046356636 成功；全部节点已 pull。测试仅用空闲6节点，无 Mooncake。
- 完整启动时依次又遇到两个与 embedding 无关的配置问题：
  - `num_speculative_tokens=5` 后 Ling QSA ring 容量为12，原来 block size 自动抬到
    1024 不能整除12 → `AssertionError: QSA ring capacity 12 must divide attention block size 1024`。
    设置 `--block-size=1152` 解决。
  - `gpu_memory_utilization=0.90` 时 1M 需要6.0 GiB KV但可用4.23 GiB（
    `block-size=1152`）→ 设 `--gpu-memory-utilization=0.95` 后能成功 ready。
  - block=1152 还要求 `--prefix-cache-retention-interval` 是1152的倍数；测试实例设
    `34560`（原32768不整除）。这些是**测试实例参数**，未改线上model176。
- **成功**：test8（model 190）`ready_replicas=1`，启动完成。
- **门槛失败并停止**：PP5（newapi-A100-0017）四张卡 `memory.free` 全是 **33 MiB**，
  远低于约定的1 GiB。因此按要求停在这里：**没有跑并发1/4/8性能测试，未测单请求
  生成速度、每步接受长度或1M TTF，也未接回Mooncake/复测质量**。
- 启动后只发过1个 `max_tokens=8` 的ping；累计指标含warmup
  (`spec_decode_num_drafts_total=2`, draft_tokens=10, accepted_tokens=1,
  verified_tokens=10`)，样本太小，不能算接受长度结论。
- 测试实例与 watcher 已清理；线上 model176仍 ready=1。要过内存门槛，需要另想方案
  （例如更换 PP 层切分把更多层移到PP0、压缩KV或调整 `gpu_memory_utilization`
  之外的手段），这超出本轮“按给定切分并门槛失败就停”的范围。

证据：本轮 server 日志位于 m 的
`/root/Models/_ling33_test/dspark_capture/test8_*.log`；commit `a2a9f3feeb`。


## 2026-12-27 追加：DSpark 0.90 速度门槛通过，窗口 KV 修复生效

- 按用户澄清，用 `gpu_memory_utilization=0.90` + `max_model_len=524288`（其余 test8 配置）
  跑 test9：PP5 idle free **2103 MiB**。并发1三次 wall **51.29/51.38/51.74** tok/s
  （decode 53.24/53.14/53.61），达标50；并发4/8每请求decode 40.43/25.35，总吞吐
  131/181 tok/s，接受长度（含bonus）1.836/1.856/1.89。
- 代码 645b64faae：LingDraftAttention 同时设置 `inner.sliding_window`（2053），
  让 MLAAttention 的 KV 规划走 SlidingWindowManager（此前只限制 decode 计算）。
  单测2 passed。镜像 arm64-sm80-v035-20261227-0408-645b64fa。
- test10：**gpu0.90 + max_model_len=1048576** 成功 ready；PP5 free **2127 MiB**。
  同 c1 prompt 三次: wall 51.53/48.91/52.37；decode 53.31/50.40/54.28；acceptance
  1.904/1.775/1.906。改前 acceptance均值1.827，改后1.862（无回归）；速度基本持平。
  注意一轮 wall 48.91略低于50，但三次 decode都≥50；门槛在改前三次 run已经通过。
- 尚未做：改后并发4/8、真正1M推理/needle、接回Mooncake、质量复测。test10 暂留运行。
  详细数据 `evidence/dspark_gate_090_20261227.md`、`evidence/dspark_window_kv_20261227.md`。
