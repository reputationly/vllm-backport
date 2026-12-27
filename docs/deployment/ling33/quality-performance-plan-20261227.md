# Ling 3.3 A100 质量/性能验证计划（2026-12-27）

目标：把1M性能、质量、复现性和DSpark的下一步拆成可验收动作，未通过前不加第二副本。

## P0：1M / Mooncake

- **已完成（有效配置）**：retention 32768改成真实
  `--prefix-cache-retention-interval=32768`；startup warmup跳过 prefix read并跑到
  `max_tokens=2`；顶层 `enable_thinking` 映射进模板。
- **已做 A/B（save_decode_cache=false，Mooncake 保留）**：
  - 只改 `kv_connector_extra_config.save_decode_cache: true -> false`，其他配置不变，
    重启后发新 salt 1M。
  - 结果：prompt 931,218，TTF 101.13s，needle 正确；把修前真值的 948,765/103.13s
    按长度折算到931,218为约101.2s，差异<0.1%。
  - PP5 `memory.free` 前后均2449 MiB。
  - 结论：**save_decode_cache=false 没有可见收益**，已恢复 `true`，当前实例2599 ready。
- **剩余**：warmup后第一条真实1M仍触发一次 `kda_gate_fwd_kernel` JIT；第二条没有。
  下一项是找到该 shape 的触发长度并补warmup，或确认代价可接受；若要继续压1M，再测试
  在 save_decode_cache=false 基础上把 retention 也恢复0，不再直接动 Mooncake 连接。

## P1：同一套题测官方 vs 自建

- 数据集：
  - GSM8K：本地 `gsm8k-test.arrow` 有1,319题；先固定随机100题，评分用最终数值答案。
  - IFEval：从 google-research/instruction_following_eval 的 `input_data.jsonl`取固定子集，
    复用其指令判定器；first pass先50题，确认 evaluator 后再扩。
  - 工具调用：自建一套（例如10-20题）不依赖外部 API 的函数/JSON schema 题。
- 约定：同一份 system/user 文本、`temperature=0`；thinking 开和关各跑一组，**明确记录
  thinking 字段**，不能把 thinking 内容当答案长度。每题至少3次（由于自建
  temperature=0仍会变），报均值/范围、题级通过率和工具调用合法率。
- 需要用户提供可用的官方 Ant Ling API key；当前机器没有留存可用 key，官方侧暂缺，
  先把本地题集/评分器跑通。

## P1：temperature=0 复现性

- 已有观测：首 token logprob 重复变化；`cache_salt` 置新不消失；seed=0无用。
- 微基准已排除：4卡 NCCL allreduce，bf16/fp16/fp32 matmul，block-FP8 Marlin linear，
  chunk_kda T30/512，sparse MLA T30/500，fused_topk，实际 e512/M30 MarlinExperts。
  只在合成 e16/M>=128 的 MarlinExperts 看到漂移，和真实短prompt不匹配。
- 下一动作：临时实例上抓一个短 prompt 的逐层 hidden/logits，找第一个发生差异的层；
  没有定位前不得宣布已修复。

## P2：DSpark

- 下载官方 `Ling-3.3-flash-dspark` 权重，核对 license/大小/与主模型接口。
- 先在测试实例验证 A100 兼容性、显存（约12.9GB）与 PP6 通信；需要把 PP5 的层移到
  PP0 才能放得下，先离线计算/试配再动配置。
- 目标：在关闭 thinking 的固定题上量TTF、decode tok/s和正确性；预期只按实测，不引用
  GB300 的1.6x作为A100结论。

## P2：第二副本

- 门：P0通过（1M性能可接受、warmup问题闭环）、质量评测可接受、共享池写入量受控。
- 通过前保持单副本；不先扩。

## 当前状态

- `ling33-a100` HEAD `66ea3b49cc`，origin 同步，未改第二副本。
- 线上 model176 实例2599，`save_decode_cache=true`，retention32768，
  warmup skip prefix，model ready=1。
- 待用户给官方 key 后做官方侧质量题；其余可先本地/测试实例进行。

## R1 状态补充（2026-12-27 07:30）

- `save_decode_cache=false` A/B 已完成并回退：931,218 tokens→101.13s，与基线按长度折算
  （约101.2s）无差别；PP5 `memory.free` 前后2449 MiB。当前实例2599，`save_decode_cache=true`。
- 已从当前6节点本地卷收集新编译的 Triton cache 并合并到 union（4163 files/197 MiB），
  重新分发到12个候选节点本地卷；NFS种子为
  `/root/Models/_gpustack/triton_seed_ling33_20261227_r3.tar`。下一次换节点重启可验证
  首条1M是否不再出现 `kda_gate_fwd_kernel` JIT。
- 仍在等待官方 API key 才能跑质量评测的官方侧；本地题集/评分器可先行。

## R2：warmup tail shape 已闭合

- 把 `VLLM_STARTUP_WARMUP_TOKENS` 从 131072 改为 **131071**（只改配置，不重建镜像）。
- 原因：131072 正好是 16 个 8192-token chunk，所有 chunk 的 T 都是 16 的倍数；真实 1M
  请求的最后一个 chunk 长度不是16的倍数，Triton 对 T 的整除性单独特化，因此首条
  1M 仍编译了一次 `kda_gate_fwd_kernel`。131071 = 15×8192 + 8191，可覆盖两种特化。
- 实测：新实例2601，warmup 日志 `prefilling 131071 random tokens`，warmup后 JIT warning
  计数为9；随后新 salt 1M（prompt 935,615，TTF103.25s，needle 407125 正确）计数
  仍为9，**0 条新增 JIT**。warmup-cache 任务完成。
- 该做法是配置层修复；任何 `VLLM_STARTUP_WARMUP_TOKENS` 恰为 `max_num_batched_tokens` 整数倍
  的模型都有同一种尾块未覆盖可能，未来可考虑在代码里默认减1。

## R3：本地质量基线（官方侧仍缺 key）

- 固定题集 + runner + IFEval 官方 strict scorer 已加入
  `docs/deployment/ling33/eval/`；详见 `eval/README.md` 与 `eval/results/README.md`。
- GSM8K 100题，temp0，thinking off，max_tokens768：**98/100 (98%)**，全部正常 stop。
  错题：gsm8k-119 算错（gold 95200，模型 99076.92）、gsm8k-1042（gold 3，模型 3.5）。
- IFEval 50题，temp0，thinking off：
  - max_tokens1024 首次：7条 length 截断，prompt 76%、instruction 83.33%（作废作对照）。
  - max_tokens2048 重跑：**50/50 stop，prompt-level 78% (39/50)，instruction-level 84.72%**。
- 但是**只有本地一轮**，没有官方同题数；temperature=0 仍有复现性风险，不能把单次
  98%/78%当成稳定精度，也不能与官网比高低。等官方 key 后同题同参数跑并多次重复。
- 工具调用题集/runner 还未完成，下一步补。


## R4：工具调用本地基线

- 新增 `eval/data/tool_calls_10.jsonl` 与 `eval/run_tool_eval.py`，10个固定工具调用
  场景（天气、计算、单位换算、计时器、消息、订单、搜索、读文件、提醒、翻译），
  同一 schemas、`tool_choice=auto`、thinking off、temp0。
- 本轮自建结果：**10/10 通过**（函数名与每个必填参数都匹配），10/10 finish 为
  `tool_calls`，0 error，没有 reasoning tokens。官方侧仍无法跑（缺 API key）。
- 仍是一轮、无官方对照；不要把这当作官方/自建能力差异。

## R5：官方同题结果

用用户 2026-12-27 提供的临时 key 跑了官方 `https://api.ant-ling.com/v1` / `Ling-3.3-flash`。
同一题面、body、temperature=0、顶层 `enable_thinking=false`；双方都是 0 reasoning tokens，
per-question prompt_tokens 完全一致（GSM8K 平均120、IFEval平均68.6）。官方 key 已在测试后
从两台机器删除，未进入 repo。

| 数据集 | 自建 | 官方 | 备注 |
|---|---:|---:|---|
| GSM8K 100 | **98/100 (98%)** | **97/100 (97%)** | 自建max_tokens768；官方1024（768的run有1个length截断）；自建错119/1042，官方1024错119/623/1042；官方两次有效run都97但错题不同（768那次错1105） |
| IFEval 50 strict | prompt **78% (39/50)**，instruction **84.72% (61/72)** | prompt **86% (43/50)**，instruction **90.28% (65/72)** | 均2048；官方1条length但该条仍通过检查；逐题在于6道有差异（official胜5、自建胜1） |
| 工具调用10 | **10/10** | **10/10** | 官方 concurrency2 首次有两个 HTTP 429，不是模型失败；concurrency1 重试10/10、0 error |

平均请求延迟（同 concurrency4，client wall clock）：GSM8K 自建12.5s vs 官方1.5s；
IFEval 自建20.0s vs 官方3.25s。官方对短输出任务快得多；网络/负载/版本未控制，
不能当硬件基准。平均 completion tokens：GSM8K 自建274.9 vs 官方268.7，
IFEval 自建472.6 vs 官方500.1（没有用显著更短输出来刷分）。

**结论**：GSM8K 持平（1题差，且两边都有 temp0 不稳定）；工具调用持平；
IFEval 官方在这50题高8个百分点（prompt-level），自建在这组题上弱一些。
样本只有50/100题、单次run、thinking off，不能延伸成“智力”结论；官方也在测试中
出现temperature0 run间错题变化。完整逐题 result 在 `eval/results/`，汇总表
`eval/results/comparison_20261227.md`。

## R5：DSpark 进展

- 已从 HF 下载并传输到 m：`/root/Models/Ling-3.3-flash-dspark`
  （draft_model.safetensors 12,857,353,806 bytes，sha256开头2381082e...；config/README/index齐全）。
- 代码检查：vLLM v0.35 已有 `LingV3ForCausalLMDSparkMLA`；但
  `BailingMoeV3Model.supports_aux_hidden_states_over_pp` 没设（默认False），
  DSpark+PP6 启动会被 `verify_supports_aux_hidden_states_over_pp` 拒绝。
  同时 DSpark 的 target_layer_ids=[55,63,71] 跨 PP4/PP5，需要把 PP5 的层挪到 PP0
  才能给 draft（约3.2GB/卡）腾显存。尚未改代码/启测试实例。

## R6：DSpark PP6 实测结论（当前不可直接启用）

- 为测试 build 了含 `a208cc4361` 的 image `arm64-sm80-v035-20261227-0050-a208cc43`
  （digest `sha256:96658a37...`；workflow 52033933092 成功），并在全部72台节点 pull。
- 用 six free nodes 创建临时 GPUStack model（`ling33-dspark-test*`，全程未动 model176），
  `--speculative-config` 为 DSpark, `num_speculative_tokens=5`, `attention_backend=TRITON_MLA`,
  `moe_backend=triton`；为隔离先去掉了 Mooncake。因 draft 约3.2GB/卡，测试将
  `VLLM_PP_LAYER_PARTITION=14,12,12,12,12,10` 把两层从 PP5 挪回 PP0。
- 官方 DSpark config.json 不能直接被 vLLM 吃：`architectures` 仍是
  `BailingMoeV3VLForConditionalGeneration`，SpeculativeConfig 会把 draft 识别成
  DeepSeek `DSparkDraftModel`；`target_layer_ids` 等还在嵌套 `dspark_config` 里。
  创建了 flat adapter config（证据 `evidence/dspark_vllm_config_adapter_20261227.json`）：
  合并 text_config 顶层字段 + 由 dspark_config 覆盖，显式 `target_depth=72`,
  `num_target_layers=3`, `target_layer_ids=[55,63,71]`, `rms_norm_eps`,
  `enable_confidence_head` 等；之后 SpeculativeConfig 正确选择
  `LingV3ForCausalLMDSparkMLA` / `LingDSparkSpeculatorConfig`。
- 给 `BailingMoeV3Model` 补 `supports_aux_hidden_states_over_pp=True`（commit
  a208cc4361）。实际启动中 PP4/PP5 logs 出现 `Using Eagle3 auxiliary layers from config:
  (55, 63, 71)`，PP aux 检查通过；随后在 PP5 的 draft 初始化报错：
  `RuntimeError: LingV3ForCausalLMDSparkMLA needs the target input embedding, but it is
  unavailable on this PP stage`（`maybe_share_target_embed`）。
- **根因/缺口**：当前 vLLM 只把 target 的 aux hidden states 跨 PP relay，input
  embedding 仍只在 PP0；DSpark draft 在 PP5 需要 target embedding 的权重，没有跨 PP
  共享/加载路径。前面还发现官方 config 的 adapter 问题与 `rms_norm_eps` 顶层字段
  缺失（後者已用 adapter 修复）。
- **结论**：DSpark + 当前 A100 PP6 **目前不能直接启用**，需要新增跨 PP 的 target
  embedding 共享/复制实现（或等上游支持）后再测 acceptance length/吞吐。未拿
  DSpark 进行任何生产流量；临时测试 model 已删除，model176仍 ready=1。不能根据
  GB300/SGLang 的 1.6x 外推 A100。

## R7：temperature=0 复现性继续排查（batch-invariant 受阻）

- 为验证 vLLM 的 `VLLM_BATCH_INVARIANT=1` 能否作为确定性方案，在临时实例（无 Mooncake、
  prefix caching off；未动 model176）上测试。用当前生产参数启动失败：
  `ValueError: Fp8 MoE backend 'MARLIN' does not support the deployment configuration
  since kernel does not support batch invariance.`
- 换 `--moe-backend triton --linear-backend triton` 同样失败：TRITON FP8 MoE 不支持当前
  block quantization 方案（W8A8 block 128x128 static / activation row128）。
- 又单独试了“仅关 prefix caching、不设 batch_invariant、无 Mooncake”的实例来验证缓存路径
  假说；该实例在有负载后分布式初始化反复失败，始终未 ready（还出现 Gloo/NCCL
  connection closed），**没有拿到可用的复现数据**，不作为对缓存假说的支持或否证。已删除，
  没有改生产。
- 本轮更新：`evidence/determinism_batch_invariant_attempt_20261227.txt`。结论：此 FP8
  MoE 部署目前无法启用 vLLM 内置 batch-invariant 模式；temperature=0 首 token logits
  漂移的根因仍未定位。
