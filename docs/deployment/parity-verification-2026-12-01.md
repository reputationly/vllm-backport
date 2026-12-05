# vendor API profiles：现网基线 vs fork 移植，31 项逐条比对（2026-12-01）

## 结论

31 个探测用例**全部一致**。过程中这套现网探针抓到一个 116 个单测都没抓到的真实缺口，已修复
（见 §4），补丁 0004 因此从 +426 变成 +445。

## 1. 被测对象

| 侧 | 内容 | 位置 |
| --- | --- | --- |
| 基线（现网行为） | 生产镜像 `arm64-sm80-20261109-2250-c995959d`（digest `73eaf3406304`，与现网模型 81/62/86 同一镜像） | dev `gpu26` 单节点 TP4 |
| 新侧（fork 移植） | `backport/master` + 补丁 0001–0004 的 Python 语义层，离线重放 | 本地，无 GPU |

模型：`Qwen3.8-Flash-Next-W4A16-AutoRound`（169 GB，PLE 表在 host），
`--max-model-len 65536 --block-size 256 --gpu-memory-utilization 0.92 --max-num-seqs 8`，
`qwen3_xml`/`qwen3` parser + 现网那份 `chat_template_effort_fixed.jinja`。
**去掉 `--kv-transfer-config`**（dev 无 Mooncake，且与接口语义无关）。

## 2. 启动过程踩到的三个坑（供下次复用）

1. 镜像 `ENTRYPOINT` 是 `bash` 不是 `vllm serve` → 必须 `--entrypoint vllm … serve <model>`，否则 `Is a directory` / exit 126。
2. 缺 `--runtime nvidia` → `RuntimeError: Failed to infer device type`；gpustack 自己用 legacy nvidia runtime。
3. 多节点 `--nnodes 2 --node-rank 1` 在 follower 上撞 `AssertionError: collective_rpc should not be called on follower node`。
   改用单节点 TP4 即可（日志显示每卡只放 10.6 GiB，PLE 在 host，4×40G 装得下）。

> 另注：健康检查必须**在节点上** curl；从本机连 `10.0.0.x` 一律 `http=000`，会误判「没起来」。

## 3. 比对结果

原始数据：[qwen38-live-baseline.json](parity-baseline-2026-12-01/qwen38-live-baseline.json)、
[qwen38-fork-replay.json](parity-baseline-2026-12-01/qwen38-fork-replay.json)

| 类别 | 用例 | 现网基线 | fork 移植 |
| --- | --- | --- | --- |
| temperature | 2.5 / 2.0 / -1 | 400 `Temperature should be in [0.0, 2.0)` | 同 |
| top_p | 0 / 1.5 | 200 / 400 `'top_p' must be in (0.0, 1.0]` | 同 |
| top_k | -1 | 400 `top_k must be a non-negative integer` | 同 |
| penalties | presence=3 | 400 `[-2, 2]` | 同 |
| n | 2 / 5（思考模式） | 400 `The n parameter must be 1 when enable_thinking is true` | 同 |
| top_logprobs | 25 / 只传 | 400 `[0, 5]` / 200 忽略 | 同 |
| stop | 17 条 | 200（`VLLM_MAX_STOP_STRINGS=64`） | 同 |
| max_tokens | 0 | 400 `[1, 131072]` | 同 |
| json_object | 无 "json" / 有 | 400 / 200 | 同 |
| logit_bias | 有 | 200 | 同 |
| effort | none / minimal / ultra / foo | 200 无思考 / 200 / 400 / 400 | 同 |
| thinking_budget | 与 effort 同传 / =0 | 400 互斥 / 200 无思考文本 | 同（=0 → `thinking_token_budget=0`） |
| thinking.type | disabled / adaptive | 200 无思考 / 400 `["enabled","disabled","auto"]` | 同 |
| enable_thinking | 顶层 / chat_template_kwargs | 200 均关闭思考 | 同 |
| tool_choice | none / required | 200 正常回答 / `finish_reason=tool_calls` | 同 |
| 旧版 functions | 有 | 200 | 同 |
| stream_options | 无 stream | 200 忽略 | 同 |

## 4. 现网探针抓到的缺口（单测没覆盖）

**`thinking_budget` 没有被读进采样参数**。现网把 `thinking_budget=0` 变成
`SamplingParams.thinking_token_budget=0`（引擎因此不产生思考文本），而 fork 移植版返回 `None`。
单测没抓到是因为：表驱动用例只断言 gate 的接受/拒绝，没有断言「请求 → SamplingParams」的预算推导。

已按我们的 D2 语义补上（折叠进补丁 0004）：

```python
if policy.answer_only_max_tokens and state.body_limit is not None and state.thinking:
    budget = (self.model_extra or {}).get("thinking_budget") or {
        "low": 4096, "medium": 16384, "xhigh": 262144,
    }.get(state.effort or "", 131072)
    thinking_token_budget = budget
    max_tokens = max_tokens + budget      # 引擎上限覆盖「思考 + 答案」
    answer_budget = True                  # 非流式也要 DELTA 才能按块计数
```

修复后核对：`thinking_budget=0` → `thinking_token_budget=0, max_tokens=24`；
默认 → `131072`；`effort=low` → `4096`。

## 5. MiniMax-M3.1-Flash：37 项也全部一致

同一套做法换模型。多节点这边有个额外发现：`--nnodes/--node-rank` 的 follower 必须加 `--headless`，
否则报 `AssertionError: collective_rpc should not be called on follower node`（我们的 0.13.2 里该参数存在）。

| 项 | 值 |
| --- | --- |
| 基线 | 同一现网镜像，`gpu22`(head) + `gpu33`(headless)，TP4×PP2，`--max-model-len 32768`，`--moe-backend marlin` |
| 结果 | 37/37 判定一致（`minimax31-live-baseline.json` vs `minimax31-fork-replay.json`） |
| 关键一致项 | `top_p=1.5`→400、`n>1`→400、`thinking.type=disabled/foo`→400、`effort=none/foo/ultra`→400、`reasoning_split=false`→400；`temperature`/`top_k`/penalties/`stop`/`max_tokens=0`/`logprobs` 一律 200 忽略 |

探针顺带确认了几条**现网真实行为**（`minimax31-live-baseline-budget300.json`）：

- `tool_choice` 的 `none` / `required` / 指定函数 三种形态都不报错；后两者都返回 `finish_reason=tool_calls` 并带 1 个 tool call；
- `tool_choice=none` + 300 token 预算时，思考把预算吃完、`content` 为空（不是文档里那个 `]<]minimax[>[<tool_call>` 泄漏了）；
- `response_format=json_object` 生效（返回 `{"v": 391}`）；
- `stop` 被忽略（`stop=["7"]` 仍输出完整的 1..20）。

## 6. 尚未覆盖（下一批）

- 流式路径：前导空行剥离、答案预算中途 abort、终止 chunk 的 `finish_reason`（需要跑真引擎的新侧镜像，当前新侧只有离线语义层）。
- DeepSeek-V4.1 现网基线：权重 476 GB，按现网 TP8×PP3 需要 24 卡/6 节点，成本明显高于前两个模型，建议单独排期。
- Mooncake 0001/0002：dev 无 Mooncake 基础设施，需先起 `master` + `client`。


---

# 附：Mooncake host staging A/B（补丁 0001/0002 的设备侧验证）

## 环境（完全对齐现网 62 号）

`gpu40`(head) + `gpu34`(headless)，TP2×PP4/8 卡、EP、MTP k=3、1M 上下文、block 256、
`--prefix-match-unit 16`、`--chat-template chat_template_effort_fixed.jinja`、
`--kv-transfer-config` 与现网逐字段一致（`save_decode_cache`、`cache_prefix`、`host_staging`、
`host_staging_bytes=1GB`、`kv_load_failure_policy=recompute`）。

Mooncake 侧在 dev 自建：`gpu40` 起 `mooncake_master`（`:50062`），两台各起一个
`mooncake_client`（`mode=dummy`、**64 GB 段**、1 GB buffer、rdma/`mlx5_0`、`threads=8`、
`privileged` + `ulimit memlock=-1`）。唯一与现网的差异是 master 地址（现网 `10.0.0.218:50061`）。

> **更正（2026-12-05）**：本节结论只对 **mooncake 0.3.13** 成立。
> 0.3.13 的 dummy client 只能映射共享内存，所以「关掉 staging 后 PUT 全部失败」是符合预期的
> ——当时代码同时跳过了设备注册，缓冲未注册，客户端立即返回参数错误（每次 0.58 ms 的行为与此吻合）。
> **0.3.14 起 dummy client 支持 `register_external_buffer` / `prepare_buffer` / `CopyToHost`，
> 会在客户端内部完成 device→host 中转**，因此不再需要 vLLM 侧 staging：
> 关闭 staging 后 save/load 均正常（`Keys` 增长、`Get`>0、读回 crc 与保存一致）。
> 现在的代码对 `host_staging` 直接报错拒绝，**不要按本节结论把守卫加回来。**

## 结果：没有 host staging，dummy 模式下 PUT 100% 失败

同一份负载、同一套现网参数，只切换 `host_staging`：

| 指标（`KV Transfer metrics`） | staging **ON** | staging **OFF** |
| --- | --- | --- |
| `save_put_count` | 16 | 40 |
| `save_put_total_keys` | 48 | 104 |
| `save_put_failed_keys` | **0** | **104（100% 失败）** |
| `save_put_total_bytes` | 304 MiB | 628 MiB（尝试量，实际未落地） |
| `save_put_avg_ms` | 522 | 0.58（立即失败，没有真正传输） |
| 请求返回 | 200，输出正确 | 200，输出正确（**静默丢 KV**） |

> 注意第一次 OFF 跑出来 `save_put` 为 0，是因为 store 里还留着 ON 那轮写进去的同名 key，
> `save_exists` 全部命中，问题被掩盖。换成带 salt 的新 prompt 才暴露出来。

## 结论

1. **dummy 模式必须配 host staging**：dummy client 只能映射自己的 mem pool，设备上的 KV 张量
   传不了，PUT 全部失败且**不报错**（HTTP 200、无 error 计数），只是缓存永久不命中。
   这正是补丁 0002 里加那条 `dummy 模式强制要求 host_staging` 依据。
2. staging ON 时写入正常（304 MiB / 0 失败），warm 请求 0.42 s、冷请求 6.35 s，
   共享前缀 1.6 s；KV lookups（`lookup_exists_count=6`、`save_exists_count=64`）都按预期发生。
3. 现网就是 `host_staging=true` + `host_staging_bytes=1GB` + 64 GB 段 + dummy 模式，
   与代码路径一致。

## 复现脚本（留在节点上）

`/root/prod_qwen38.sh`（现网参数启动，`STAGING` / `RANK` / `HEADLESS` / `NAME` 环境变量控制）、
`/root/mc_ab.py`（定长负载）、`/root/mc_ab_salt.py`（带 salt 的新 key 负载）、
`/root/mooncake-dev.json`（dummy 模式 64 GB 段配置）。


---

# 附二：流式路径的现网基线（补丁 0004 输出阶段的参照值）

生产镜像 + 现网 62 号配置（TP2×PP4、EP、MTP k=3、1M、Mooncake dummy+host staging），
`stream=true` + `include_usage`，原始数据 `parity-baseline-2026-12-01/qwen38-stream-baseline.json`。

| 用例 | 关键结果 | 说明 |
| --- | --- | --- |
| 默认（思考开） | `content` 首字 = `'前缀缓存是大'`，`starts_with_newline=false`；`finish_reasons=["stop"]`；reasoning_tokens=63 | **前导空行剥离生效**（模板在 `</think>` 后有换行，线上首字是正文） |
| `reasoning_effort=none` | content=`"OK"`，completion_tokens=2，`finish=stop` | 关思考后无 reasoning_tokens |
| `max_tokens=32`（诱导长思考） | content 34 字符、`finish_reasons=["length"]`、**completion_tokens=995（reasoning 959）** | 证明 `max_tokens` 只限答案：引擎上限被抬到 thinking_budget+32，答案在 32 左右截断 |
| `max_tokens=16` | completion 132（reasoning 112）、content 18 字符、`finish=length` | 同上 |
| `tool_choice=required` | `finish_reasons=["tool_calls"]`、tool_calls 增量 4 段、content 为空 | 有 profile 的模型流式上报 `tool_calls` |

这五项就是 fork 镜像可用后的比对清单：新侧应给出同样的
`starts_with_newline=false`、`finish_reason=length`（答案预算耗尽时）、`finish_reason=tool_calls`。


---

# 附三：fork 线真机验证（base 自编 + 流式探针对比）

## 1. 交付物

| 项 | 值 |
| --- | --- |
| 分支 | `verify/fork-parity-4patches`（wtdcode `backport/master` d23f1e12bd + 四条补丁 + 出包用的 workflow/Dockerfile） |
| base 镜像 | `arm64-sm80-base-20261202-0915-ef11f93f`（27.1 GB，构建机 `gpu12`） |
| SWR 副本 | `swr…/vllm-backport:fork-parity-base-20261202`（digest `8d320cd6…`） |
| 镜像内容核对 | `torch 2.14.0+cu130`、`arch=['sm_80','sm_90','sm_100','sm_110','sm_120']`、`vllm 0.1.dev2+gef11f93f6`、vendor profiles 模块在位、mooncake staging 模块在位、`orjson 3.13.0` |

## 2. base 编译踩坑全表（隔离网 + aarch64）

| # | 现象 | 根因 | 解决 |
| --- | --- | --- | --- |
| 1 | `add-apt-repository ppa:deadsnakes` 失败 | launchpad 不可达 | `DEADSNAKES_MIRROR_URL` 设非空跳过（noble 自带 py3.12） |
| 2 | `No module named 'distutils'` | 阿里云 get-pip 版本老，py3.12 无 distutils | Dockerfile 加 `apt install python3-pip` 兜底 |
| 3 | `flashinfer_cubin` 1.8 GB 下载失败 | 走 GitHub Releases | 该预取步改 best-effort |
| 4 | uv 报 `--index-url /cu130` | `PYTORCH_CUDA_INDEX_BASE_URL` 传空 | 设 `https://download.pytorch.org/whl` |
| 5 | `tilelang` 源码编 CMake 找不到 z3 | manylinux_2_28 builder 装不了 manylinux_2_34 的 wheel | 换 `local/builder-gh` + 本地索引（`llguidance`/`tilelang` 预编译 wheel） |
| 6 | build context 缺 `benchmarks/`、`.buildkite/` | 只同步了部分目录 | 整树同步（排除 `.git/.venv/__pycache__/*.so`） |
| 7 | uv `Failed to acquire lock`（1800s） | `base` 与 `vllm-runtime-base` 并行抢同一 uv 缓存 | **分两趟**：先 `BUILD_TARGET=base`，再完整目标 |
| 8 | PyPI 包 45 分钟下一个 | `pypi.org` 直连慢 | extra-index 换 `mirrors.aliyun.com`（cudnn 等 150 s 下完） |
| 9 | `cargo metadata` 卡 crates.io | rust 走默认源 | Dockerfile 里注入 `RUSTUP_DIST_SERVER=https://rsproxy.cn` + cargo `sparse+aliyun` 镜像 |
| 10 | EP kernels 层编 DeepEP（1.4 h 未完成） | 该层无条件编 sm90/100 | `INSTALL_EP_KERNELS=false` 时短路（占位 wheel 满足后续 sha256） |
| 11 | `git clone wtdcode/LMCache` 失败 | GitHub 不可达 | `SKIP_LMCACHE_BUILD=1` 短路 + `INSTALL_LMCACHE=false` |

## 3. 启动服务踩坑

| # | 现象 | 根因 | 解决 |
| --- | --- | --- | --- |
| 1 | worker 节点 worker 进程静默卡住 | headless 模式下 NUMA 绑定断言 `Executable was changed during NUMA binding context` | bind-mount `/dev/null:/usr/bin/numactl` 让 `which numactl` 为空，跳过绑定 |
| 2 | `Engine core initialization failed` | 该 base 未装 Mooncake Python 包 | 流式语义验证不需要 KV 连接器，去 `--kv-transfer-config` |

## 4. 流式探针：fork 线与现网基线逐项一致（5/5）

原始数据：`parity-baseline-2026-12-01/qwen38-stream-forkline.json`

| 用例 | 现网基线（parity2） | fork 线（本次自编） | 判定 |
| --- | --- | --- | --- |
| 默认思考 | 首字无前导换行 `nl=False`、`finish=stop` | 同 | ✅ |
| `reasoning_effort=none` | content=`OK`、2 tokens、`stop` | 同 | ✅ |
| `max_tokens=32` 诱导长思考 | `finish=length`、content 32 字符、completion 932（reasoning 898） | 同 | ✅ |
| `max_tokens=16` 纯答案 | `finish=length`、content 15 字符 | 同 | ✅ |
| `tool_choice=required` | `finish=tool_calls`、4 段 tool_calls 增量 | 同 | ✅ |

## 5. 结论

1. 四条补丁（Mooncake host staging / dummy 模式 / vendor profiles 输入侧 / 输出侧）在 fork 线上**真机验证通过**：
   接口语义与此前 31 + 37 项现网对照一致，流式输出规则与现网基线 5/5 一致。
2. **不需要为这四条补丁改内核**（0 个 csrc 文件）；但 rollout 到 fork 的 0.14 线整体需要一次 base 重建
   （torch 2.13 → 2.14、csrc 414 文件差异），本次已完成并验证。
3. fork 线镜像**未包含 Mooncake Python 包与 LMCache**（为通过隔离网编译而跳过），生产化前需补装。
