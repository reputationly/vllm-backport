# Ling-3.3-flash on A100 (SM80) — v0.35-a100 适配记录

日期：2026-12-26。分支：`ling33-a100`（从 `port/v0.35.0-a100` @ `1d9c0f28ce` 拉出）。
代码 worktree：`.agents/worktrees/ling33-a100`。

## 结论

- 在 **6 台 4×A100-PCIE-40GB（共 24 卡）** 上加载真实权重并跑通 API。
- **TP4 × PP6，`--nnodes 6`**，每个节点是一个 PP stage；6 台均以维护模式独占。
- 权重 527.7 GiB（53 个分片）加载成功；PP0 报告 `Model loading took 20.67 GiB`。
- KV cache（`kv-cache-dtype=auto`）：32k 配置下 `13.29 GiB` / `1,274,917 tokens`；
  1M 配置（`max-model-len=1048576`）下 `13.13 GiB` / `2,028,984 tokens`，
  `Maximum concurrency for 1,048,576 tokens per request: 1.93x`。
- 使用 **`FULL_DECODE_ONLY` CUDA graph** 后，单请求输出约 22–26 tok/s，c=4 约 73–80 tok/s。
  同样配置 `--enforce-eager` 时单请求只有 ~4.6 tok/s（见下）。
- 真实权重文本、稀疏长上下文（26,039 prompt tokens）和图片输入均通过；详见「验证」。
- **1M 冷请求优化后已接近 DSv4.1**：同为 24 卡、954k prompt tokens，优化前 TTF
  **2,197.2 s / 434.4 tok/s**；优化后冷请求（JIT 已热、prefix cache 0 命中）
  **77.74 s / 12,276.5 tok/s**，提升 **28.3×**。对比 DS4.1 同规模 73.9 s / 12,915 tok/s，
  只差约 **5%**（12-07 最新记录的 ~20K tok/s 则仍比本次快约 1.6×）。
  新进程首个请求会多 ~23 s Triton JIT（101.03 s），详见「1M 冷请求」。
- 这是 **可运行的适配与测试结论**，尚未做生产级通用性评测（见「限制」）。

## 使用的 6 台节点

`ssh m` 上通过 GPUStack API 选出的 6 台 ready 且无 vLLM 实例的 A100 节点（4×A100-PCIE-40GB，GPU 仅 4 MiB、
CPU 可用内存约 170–172 GiB）。测试期间把它们的 GPUStack `maintenance` 置为开启，备份在
`m:/root/ling33_workers_backup_20261226-142638.json`。

| rank | ssh 别名 | GPUStack worker 名 | 管理网 IP |
|---:|---|---|---|
| 0 | `newapi-A100-0004` | `newapi-A100-0004` | 10.0.0.52 |
| 1 | `newapi-A100-0038` | `newapi-A100-0038` | 10.0.0.101 |
| 2 | `newapi-A100-0051` | `newapi-A100-0051` | 10.0.0.106 |
| 3 | `newapi-gpucheck-0003` | `gpucheck-1-0003` | 10.0.0.129 |
| 4 | `newapi-gpucheck-0004` | `gpucheck-1-0004` | 10.0.0.205 |
| 5 | `newapi-gpucheck-0005` | `gpucheck-1-0005` | 10.0.0.226 |

另 4 台 idle A100 都带故障并处于 maintenance，未使用：0009（RDMA/Mooncake 异常）、0040（Xid 79 掉卡）、
0054（死机）、gpucheck-0010（mlx5_3 CRC）。

网卡：管理网 `enp131s0f0`。RoCE 环测只有 **mlx5_0 / mlx5_2** 双向可通，mlx5_1/mlx5_3 100% loss，
因此启动环境使用 `NCCL_IB_HCA=mlx5_0,mlx5_2`、`NCCL_IB_GID_INDEX=3`。

镜像使用现成 **v035** 镜像：

```
crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-backport:arm64-sm80-v035-20261223-2257-1d9c0f28
```

（Python 3.14 / torch 2.14 / vLLM 0.35.0）。没有重建镜像：把镜像里的
`/usr/local/lib/python3.14/dist-packages/vllm`（440M，含 9 个 `.so`）拷出来后叠加本仓 `vllm/` 源码，
放在 NFS：`/root/Models/_ling33_test/vllm`，容器里用 `-v ...:.../vllm:ro` 覆盖。Triton 编译缓存
持久化在每台节点本地 `/root/ling33_test/triton_r<rank>/`（挂到容器的 `/root/.triton`）。

## 代码改动

基线 `port/v0.35.0-a100` @ `1d9c0f28ce`，6 个代码提交：

| commit | 内容 |
|---|---|
| `95aef5d07b` | 移植上游 `3e2f60fe7a` **Bailing V3 重构**（KDA 优化/C-SA 前置、权重/量化逻辑拆分，代码移动到 `vllm/models/bailing_v3/`） |
| `e811d651eb` | 移植上游 `14ba2347ad` **Ling 3.3 Flash CSA + MLA DSpark 支持**（含 `w_kc`/`w_vc`→`kv_b_proj` 合并、`layer_types`、1M context config） |
| `043ff33bcd` | **A100/v0.35 兼容层**：移植旧 A100 线的 `TRITON_MLA_SPARSE` 后端 + Triton sparse MLA kernel + `fp8_sm80` LUT；新增 backend enum 与 CUDA MLA backend 优先级；补 `GDNAttentionMetadata.convolve_decodes_separately` 默认字段；去掉 v0.35 没有的 `create_conv_temporal_state_spec()` KDA kv-cache override |
| `1ea792bddb` | **SM80 CSA indexer 修复**：`_score_paged_keys` 的 query/key FP8 用 `fp8_sm80` e4m3→bf16 LUT 解码，避开 A100 Triton 不支持 `fp8e4nv` 类型的问题；ruff 修复 |
| `ebe6307d61` | **SM80 1M prefill 优化**：新增 `csa_prefill_sm80.py`（QSA 风格 Triton BF16 score kernel + DS4.1 的 `top_k_per_row_prefill`），`LingCSAIndexer._forward_eager` 在 A100 走该路径；1M 冷 TTF 2197.2 → 77.74 s |
| `2bd45d32d7` | **prefill host-sync 清理**：CSA wrapper 去掉 `int(visible[-1])` 同步；KDA `chunk_kda` 传入 GDN metadata 已由 CPU 预计算的 `chunk_indices`，避免每层 `prepare_chunk_indices().tolist()`；1M TTF 无可测变化（77.71 s），保留 |

关键点：

- A100 没有原生 FP8 Tensor Core，Ling 3.3 的 block-FP8 权重由 **Marlin** 走 W8A16；
  需要 `--moe-backend marlin`。GPUStack 现网 qwen4 的 A100 部署用的也是 marlin。
- 上游 Ling 3.3 的 sparse MLA 只对 H100/H200 (SM90) / B300 验证。A100 上的 `FLASH_ATTN_MLA_SPARSE`、
  `FLASHMLA_SPARSE`、`FLASHINFER_MLA_SPARSE_*` 的 `supports_compute_capability` 都是 90/100/120，
  所以 SM80 上必须追加 `TRITON_MLA_SPARSE`（从旧 A100 线的 `minimax-m31-a100` 移植）。
  实际启动日志显示 9 个 1/8 层的 full-attention 都选中了 `TRITON_MLA_SPARSE`，63 个 KDA 层走 `GDN_ATTN`，
  indexer 使用 `LING_CSA_INDEXER`（raw + compressed 两个 cache）。
- SM80 Triton 不能编译 `fp8e4nv`。仓库旧 A100 线已有 `vllm/v1/attention/ops/fp8_sm80.py`
  （e4m3 编解码 LUT），我们把它和 kernel 一起移植，并让 CSA decode 的 query **和** key 都走 LUT 解码。
- `--block-size 128` 会被 vLLM 自动提高到 1024（“ensure attention page size >= mamba page size”），
  KV cache group 为 9 组（8 个 1024-token 组 + 1 个 4-token 组，按 LCM 取 1024）；日志：
  `kv cache group sizes (1024, 1024, 1024, 1024, 1024, 1024, 1024, 4, 1024)`。
- DSpark 的 MLA draft 代码已随上游提交合入，但本机没有 `Ling-3.3-flash-dspark` 权重，未验证。

## 启动

每台的脚本在 `docs/deployment/ling33/launch_rank.sh`（与集群上 `/root/Models/_ling33_test/launch_rank.sh` 一致）。
在一台能 ssh 到 6 台节点的机器上：

```bash
for spec in "0 newapi-A100-0004" "1 newapi-A100-0038" "2 newapi-A100-0051" \
            "3 newapi-gpucheck-0003" "4 newapi-gpucheck-0004" "5 newapi-gpucheck-0005"; do
  set -- $spec
  ssh "$2" "bash /root/Models/_ling33_test/launch_rank.sh $1"
done
```

核心参数（省略环境变量）：

```
vllm serve /root/Models/Ling-3.3-flash \
  --served-model-name ling-3.3-flash \
  --tensor-parallel-size 4 --pipeline-parallel-size 6 \
  --distributed-executor-backend mp \
  --nnodes 6 --node-rank $RANK \
  --master-addr 10.0.0.52 --master-port 42035 \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 1048576 --gpu-memory-utilization 0.92 \
  --max-num-seqs 8 --max-num-batched-tokens 8192 --block-size 128 \
  --disable-extensible-kv-cache \
  --trust-remote-code --disable-custom-all-reduce \
  --moe-backend marlin \
  --enable-auto-tool-choice --reasoning-parser ling3 --tool-call-parser ling3 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --distributed-timeout-seconds 3600 --cpu-distributed-timeout-seconds 3600
```

- rank 0 提供 API；rank 1–5 带 `--headless`。
- **`--disable-extensible-kv-cache`** 是本次 smoke 的加速选择：v0.35 默认开启 extensible KV，
  启动会先跑 8192-token 的 sizing warmup；在 A100 上每个 PP stage 要分别编译 KDA Triton autotune，
  首次极慢（我们先用它跑了一次默认启动，确认卡在 Triton autotune 而非挂死）。最终测试为了尽快收敛关掉了它；
  KV 容量仍由 profile + `0.92` 预算正常算出（13.29 GiB）。要上生产可以在缓存已暖后去掉此参数。
- `--enforce-eager` 没有使用；用 `mode=0 + FULL_DECODE_ONLY` 抓了 decode CUDA graph（capture sizes [1,2,4,8]）。
  Eager 下同模型单请求仅 ~4.6 tok/s，Graph 后 ~22–26 tok/s。
- 环境变量包含：`VLLM_HOST_IP`（各机 `enp131s0f0` IP）、`NCCL/GLOO_SOCKET_IFNAME=enp131s0f0`、
  `NCCL_IB_HCA=mlx5_0,mlx5_2`、`NCCL_IB_GID_INDEX=3`、`NCCL_ALGO=Ring`、`NCCL_PROTO=Simple`、
  `NCCL_CROSS_NIC=0`、`NCCL_IB_TIMEOUT=22`、`OMP_NUM_THREADS=8`、`VLLM_MAX_STOP_STRINGS=64` 等（完整见脚本）。
- 首轮测试不挂 Mooncake，不挂 `MOONCAKE_CONFIG_PATH`；`mooncake_client` 容器未动。
  生产上线后已补接共享池，见下面「Mooncake 共享池接入」。

覆盖层重建（供复现）：

```bash
# 本地：打源码 tar（只含 py/资产，.so 来自基础镜像）
tar czf /tmp/vllm_ling33_src.tar.gz --exclude='__pycache__' vllm
# m:/root/Models/_ling33_test/vllm_src.tar.gz 同步给各 node
# 每个 node（或先做一份放 NFS）：
docker create --name ling33_cp <v035 镜像>
docker cp ling33_cp:/usr/local/lib/python3.14/dist-packages/vllm /root/ling33_test/vllm
docker rm ling33_cp
tar xzf /root/Models/_ling33_test/vllm_src.tar.gz -C /root/ling33_test
```

## 验证结果

### 文本/推理

真实权重、`enable_thinking=false`：

| prompt | 输出 | 备注 |
|---|---|---|
| `1+1=? Answer with just the number.` | `2` / `1+1=2` | 两次一致 |
| `9.11 和 9.9 哪个大？` | `9.9` | |
| `用三句话解释什么是前缀缓存。` | 语义正确的三段中文 | 71 输出 token，耗时 2.59s |

- `enable_thinking=true` 时 `--reasoning-parser ling3` 会把思考内容放到 `message.reasoning`，最终答案在 `content`；
  已核对 9.11 vs 9.9 返回 `9.9`。
- **26,039 prompt tokens** 的长上下文（约 26k 重复英文 + 问题）返回 `4`；优化前整次请求
  8.35s，优化后同一测试 3.93s。
  触发的是非 dense 的 CSA top-k 路径（`index_topk=2048`、`ratio=4`；阈值 ~2052 tokens）。
- 文本 smoke 的中间输出中 `1+1`、9.9、前缀缓存解释、多步水池题都正常；思维链模式下未跑到 500 token 的最终答案就
  截断到 max_tokens，属于测试参数问题，不是模型错误。
- 4k/26k prompt 走 CSA 稀疏路径，返回正确 `4`，没有崩溃。

### 图片

用一张 224×224 的红底 + 白方块 + 蓝圆心的图片，`--language-model-only` 关闭后的完整多模态服务
（`--enable-auto-tool-choice --reasoning-parser ling3 --tool-call-parser ling3`）：

```
Describe this image: what colors and shapes do you see?
→ "A red square background with a white square centered inside it,
    and a blue circle centered within the white square."
```

服务日志有 `Application startup complete`，LLM 文本和图片均在同一完整服务上验证。视频未测试。

### 性能（`perf_probe.py`，`enable_thinking=false`，输出 64 token/请求，各 8 请求，0 error）

| 并发 | 总 wall | 输出吞吐 | TTFT p50 | TPOT p50 |
|---:|---:|---:|---:|---:|
| 1 | 17.72 s | 25.95 tok/s | 0.531 s | 29.8 ms |
| 4 | 6.28 s | 73.38 tok/s | 0.870 s | 39.3 ms |

- 数据文件：`evidence/perf_multimodal_nothink.json`（完整多模态配置，图+文服务，thinking 关闭）；
  `evidence/perf_text_graph.json`（text-only 配置，thinking 默认开；probe 计的是 `content`/`reasoning_content`，数值略高但不含思考字段）。
- Eager 对照（text-only 配置、同一单请求 streaming，`max_tokens=128`）：4.57 tok/s、TTFT 0.559s；
  开启 `FULL_DECODE_ONLY` 后同一请求：21.66 tok/s、TTFT 0.564s。两者都是单请求近似；详细比较建议用同一 probe。
- 上面的性能数据是 `--max-model-len 32768` 下的 32k 配置（KV 13.29 GiB；text-only 13.99 GiB）；
  1M 配置下 KV 为 13.13 GiB，冷请求数据见下一节。
- 启动耗时（缓存暖后）：真实权重加载 223–431 s（NFS 读，取决于 page cache），
  `init engine (profile, create kv cache, warmup model)` 24–30 s；Graph capture 1–2 s，0.08 GiB。

### 1M 冷请求与 DeepSeek-V4.1-Flash 对比

把 `--max-model-len` 改为 `1048576` 再启动，日志：
`Available KV cache memory 13.13 GiB`、`GPU KV cache size 2,028,984 tokens`、
`Maximum concurrency for 1,048,576 tokens per request: 1.93x`。1M 的长度、容量和 API 都支持。

**优化前**（`evidence/perf_1m_cold.json`）：954,417 prompt tokens 的冷请求 TTF **2,197.2 s**，
prefill 434.4 tok/s。**2026-12-26 晚优化后**（commit `ebe6307d61`，`evidence/perf_1m_cold_optimized.json`）：
同一台 6 节点服务、同一个 1M 配置，首请求（新进程、JIT 未热）用 `SALT=form-compare` 的
954,417-token prompt 测得 TTF 101.03 s；紧接着换全新 salt 发第二个 954,411-token 冷请求
（`prefix_cache_hits_total=0`，此时 JIT 缓存已热）得到下表结果：

| 项 | 优化前 | 优化后（JIT 已热，冷 prompt） | DS4.1 同规模 |
|---|---:|---:|---:|
| prompt tokens | 954,417 | 954,411 | 954,429 |
| 冷 TTF | **2,197.2 s（36.6 min）** | **77.74 s** | **73.9 s** |
| prefill | **434.4 tok/s** | **12,276.5 tok/s** | **12,915 tok/s** |
| 总时间（含 32 输出 token） | 2,198.21 s | 78.64 s | — |
| 输出 TPOT | 32.6 ms | 28.9 ms | — |
| `prefix_cache_hits_total` | 0 | 0 | 冷请求 |

- **优化后相对优化前：TTF / prefill 改善 28.26×**。
- 对 DS4.1 同规模 954,429-token 的 73.9 s / 12,915 tok/s：**TTF 只差约 5.2%，prefill 吞吐是它的 95.1%**。
- 12-07 升级复盘另记录 DS4.1 冷 ~888–900K token 到 **38–46 s / ~20K tok/s**（一例受 save 流量干扰
  为 64.1 s）。按这个最新生产记录，本次 12,276 tok/s 还差约 1.63×；该数字是 12-07 文档记录，
  不是今天同一时段的 A/B 复测。
- 两个请求完成后 `vllm:prompt_tokens_total=1,908,828`、`generation_tokens_total=64`、
  `prefix_cache_hits_total=0`；服务接着正确回答 26,039-token 的 `4`（耗时 3.93 s，优化前同一测试 8.35 s）
  和简单聊天 `1+1=2`。1M 长度 needle 测试 3/3 命中，见下节。

#### 配置差距（当前 GPUStack 查到的 DS4.1 配置）

| 项 | Ling-3.3-flash（本次） | DeepSeek-V4.1-Flash 现网 |
|---|---|---|
| 卡数 / 节点 | 24 × A100-40GB / 6 节点 | 24 × A100-40GB / 6 节点 |
| 模型层数 | 72 | 40 |
| 并行 | **TP4 × PP6** | **TP8 × PP3** |
| PP 切层 | 默认均匀（每段 12 层） | `VLLM_PP_LAYER_PARTITION=8,6,26` |
| `max-model-len` | 1,048,576 | 1,048,576 |
| `max-num-batched-tokens` | 8,192 | 8,192 |
| `max-num-seqs` | 8 | 16 |
| block size | 请求 128，因 mamba page 对齐自动变 1024 | 128 |
| KV dtype | `auto`（MLA BF16 + CSA 压缩 cache FP8） | `nvfp4_ds_mla` |
| KV / 容量 | 13.13 GiB / 2,028,984 tokens（1M 并发 1.93×） | 配置 nvfp4 + Mooncake；本表未列容量 |
| KV connector | 首轮测试无；上线后已补 | `MooncakeStoreConnector` + `cache_prefix` + `lookup_timeout_s=15` |
| speculative decode | 无 | `dspark`, `num_speculative_tokens=5` |
| CUDA graph | `FULL_DECODE_ONLY`，capture [1,2,4,8] | `FULL_DECODE_ONLY` + `decoder_replay_cudagraph_capture_sizes`（至 2048）+ `--swa-bounded-replay` |
| prefill/indexer | `TRITON_MLA_SPARSE`；**CSA indexer 走 QSA 风格 Triton score + `top_k_per_row_prefill`** | DeepGEMM MQA prefill；`VLLM_MQA_PREFILL_GROUP=6`、`--long-prefill-token-threshold=2048` |
| 其他 | `--disable-extensible-kv-cache`、`--moe-backend marlin`、`--disable-custom-all-reduce` | Mooncake、DSpark、`VLLM_STARTUP_WARMUP_TOKENS=131072` 等；同样 `--disable-custom-all-reduce` |
| `gpu-memory-utilization` | 0.92 | 0.93 |

#### 优化：借鉴 QSA 与 DSv4.1 的 SM80 prefill 路径

旧 fallback 在 `LingCSAIndexer._forward_eager`：不满足 `has_device_capability(90)` 时
`use_fused_csa/use_fused_prefill` 都是 false，走 `csa_block_scores` 的
`torch.einsum(..., query.float(), keys.float())` + `csa_select_tokens` 的 `argsort`。
1M 时 `total_blocks` 约 238k，`tile = 4_194_304 // (32 * total_blocks)` 降到 1，
变成逐行 FP32 scoring + 大数组 argsort，py-spy 也显示忙栈都在这两处。

新增 `vllm/models/bailing_v3/nvidia/ops/csa_prefill_sm80.py`，直接复用仓库里已经适配过 SM80 的模型：

- **QSA 的 Triton prefill kernel 形状**（`vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` 的
  `_qsa_mqa_paged_prefill_kernel`）：在 kernel 内用 BF16 输入、FP32 累加做 `tl.dot`；
  把 Ling 的 per-(row,head) gate 和 per-block key scale 乘进 score。
  A100 的 shared memory 不能直接照搬 QSA 的 `TILE_R=64`（NumHeads=32 时要 548KB，A100 上限约 166KB），
  我们调到 `TILE_R=8`，A100 上 8192 行 × 238k blocks 的 score 时间约 0.18s（之前同类一层的
  `einsum+argsort` 估算 11.7s）。
- **DSv4.1 SM80 的 `top_k_per_row_prefill`**（`vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/indexer.py`
  也用它）：对每行可见的 `complete_blocks` 做 top-512 块选择；随后按原 `csa_select_tokens` 语义排序、
  展开成 token indices、补 causal tail，并保留 `complete_blocks <= 512` 时的 dense 分支。
- `LingCSAIndexer._forward_eager` 在 `is_device_capability_family(80)` 且
  `(n_heads, head_dim, ratio, budget) == (32, 128, 4, 2048)` 时走新路径；
  其它平台/参考路径不变。
- 等价性：在 blocks=1008 和 **237,502**（约 1M prompt 的实际块数）的合成 A100 测试中，
  新路径输出与原 fallback **逐 token 完全一致（ndiff=0）**；dense 边界 2047/2048/2050 也一致。

### 进一步优化尝试与 1M needle

为判断 77.7 s 还有多少空间，在 1M 冷请求期间对 6 个 PP stage 做了 95 秒 py-spy 采样，
并用 nvidia-smi 每秒记录每张卡利用率。6 个节点在 TTF 窗口的 4 卡平均 GPU 利用率约 **99.4–100%**，
说明当前 77.7 s 不是 PP 空泡或调度 idle。主要忙栈是 KDA prefill 的
`chunk_kda_fwd -> prepare_chunk_indices`（`.tolist()` host sync）和新的
`csa_prefill_indices_sm80`。

- 尝试 A（保留，`2bd45d32d7`）：去掉 CSA wrapper 的 `int(visible[-1])` host sync；
  让 Ling KDA 用 GDN metadata 已经由 CPU 预计算的 `m.chunk_indices` 传给 `chunk_kda`
  （省掉每层每块的 `prepare_chunk_indices().tolist()`）。1M 冷 TTF 77.71 s（原 77.74 s，噪声内），
  26k 3.70 s（原 3.93 s）。消除了 `chunk_kda_fwd -> prepare_chunk_indices` 每层每块的 KDA 同步，以及 9×117 次 CSA 的 GPU→CPU 同步，保留。但复盘发现 `solve_tril` 仍每层同步一次，“已消除全部 KDA 同步”的说法不成立（已由后续修复去掉）。
- 尝试 B（回退）：`--max-num-batched-tokens 8192 -> 16384`。第二个冷请求 TTF 80.10 s（慢约 3%），
  且 KV 容量从 2,028,984 降到 1,412,469 tokens（1M 并发 1.93→1.35×）。回退到 8192。
- 尝试 C（失败，回退）：按 DS4.1 的 **TP8×PP3**（24 层/stage、同 24 卡）重新起服务。
  每卡模型权重加载到 32.69 GiB（TP4 时 20.67 GiB），PP2 在 `MarlinExperts` 的
  `gptq_marlin_repack` 阶段 OOM（CUDA 39.48/39.49 GiB）。要先重排 PP 层/EP/内存才能谈，
  当前 24 卡上不可直接落地，已回退 TP4×PP6。
- 当前最优仍是 **77.7 s**（best 77.66 s，方差约 ±0.1 s）；要继续明显下降需要 kernel 级工作
  （KDA Triton prefill、MoE/linear 等）。仓库的 FlashKDA C extension 只编译 SM90/SM100/SM120，
  A100 没有可用二进制，当前 KDA 只能走 Triton。

#### 1M needle 测试

在 ~955k-token 的中文背景中插入唯一 needle（“秘密暗号是 482713”），末尾要求“只回答6位数字”；
`enable_thinking=false`、`temperature=0`、`max_tokens=64`。分别测试 10% / 50% / 90% 深度，
均用不同 salt 使内容独立：

| needle 深度 | prompt tokens | 回答 | TTF |
|---:|---:|---|---:|
| 10% | 954,980 | **482713** | 77.66 s |
| 50% | 954,775 | **482713** | 80.87 s（该轮服务首个请求） |
| 90% | 955,358 | **482713** | 77.69 s |

**3/3 命中**，答案完整无多余内容；原始结果在 `evidence/needle_1m.json`。

### 单元测试（本地 CPU）

```
pytest tests/models/bailing_v3 \
       tests/model_executor/test_bailing_mrope.py \
       tests/transformers_utils/test_bailing_moe_v3_vl_config.py -q
# 30 passed, 29 skipped
```

review 时补回了上游的 `tests/config_utils.py`，并新增
`tests/models/bailing_v3/test_csa_prefill_sm80.py`（SM80 prefill 与旧 fallback 的 CUDA 对拍），
原先 collection error 的 config test 现在 10 passed。

## 生产上线（2026-12-26）

### 合入、review 修复与镜像

- 合入的是 v0.35 主干 **`port/v0.35.0-a100`**（不是旧 `master`；旧 master 没有 v0.35 的
  `vllm/models/bailing_v3`）。`1d9c0f28ce` -> `61360bb495` -> review 修复后的
  **`9202146997`**，已 push 到 origin。
- 两份独立 review 的阻塞项已修复：`MLAAttention` 对 `keeps_raw_kv_bytes`
  跳过 fp8 view（`--kv-cache-dtype fp8` 在 SM80 之前会编译失败）；`TRITON_MLA_SPARSE`
  只声称支持 bf16 输出；补回 `tests.config_utils`；新增 SM80 prefill 对拍测试。
  新镜像/新容器的冷 Triton 编译约 13 分钟，然后 `Startup warmup finished in 188.8s`，第一次生产 1M
  请求 TTF **77.29 s**（dev 首个请求 80.87 s、无 warmup 时 101.03 s）。
- GitHub Actions `build-arm64-unified.yml` run **51940165424**（ref 为 trunk）成功：
  immutable tag **`arm64-sm80-v035-20261226-1119-92021469`**，
  digest **`sha256:1068dc0347364fc8e3ac704d953549f225790b0da630d996162f3f58246fd002`**，
  commit `9202146997`。仓库：
  `crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-backport`。
- 编译扩展审计：该 diff 没有改动 csrc/cmake/rust，workflow 的 native-input guard 通过；
  SM80 路径只需要 base 里已有的 `_C.top_k_per_row_prefill`（`_flashkda_C` 只有 SM90+
  构建，A100 仍走 Triton KDA），没有新增缺失的 C++ 算子。`torch.cuda.get_arch_list()`
  含 sm_80；六个 worker 日志无 Traceback / CUDA error / fp8e4nv-not-supported。
- 镜像已预置到 **72/72 台 SSH 可达的 llm 节点**（含 68 台 ready，image ID
  `sha256:1068dc0347...` 逐台核对）。唯一未预置的 `gpucheck-1-0011` 是已关机/SSH 不通的
  maintenance 节点，GPUStack 不会调度到它。

### GPUStack 配置与启动

| 项 | 值 |
|---|---|
| backend version | `v035-ling33-20261226-custom`（加在 vLLM backend id 1/20/21） |
| model / route | **176** `ling-3.3-flash` / **115** `ling-3.3-flash`（authed） |
| replicas | **1**（6 节点 / 24 张 A100-40G；余 6 台空闲节点保留） |
| 首轮节点 | head `newapi-A100-0013` (10.0.0.69:40017)，sub `newapi-A100-0044`、`newapi-A100-0019`、`newapi-A100-0017`、`gpucheck-1-0004`、`newapi-A100-0051`（Mooncake 重启后换到下一节所列节点） |
| TP / PP | `--tensor-parallel-size=4 --pipeline-parallel-size=6` |
| 其他 args | max-model-len 1048576、max-num-batched-tokens 8192、max-num-seqs 8、gpu-mem 0.92、block-size 128、`--disable-extensible-kv-cache`、`--moe-backend=marlin`、`--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'`、ling3 parsers |
| env | `VLLM_STARTUP_WARMUP_TOKENS=131072`、`VLLM_USE_BREAKABLE_CUDAGRAPH=0`、`VLLM_MAX_STOP_STRINGS=64`、`OMP_NUM_THREADS=8`、`NCCL_ALGO=Ring`、`NCCL_TIMEOUT=3600` 等（未写死 `NCCL_IB_HCA/GID`） |

首轮容器首次日志 19:49:43 到端口可用 20:18:04，共 **28m21s**：权重加载（NFS 冷读）
537.9 s、冷 Triton 编译约 13 分钟、`VLLM_STARTUP_WARMUP_TOKENS=131072` 188.8 s；
Mooncake 那次重启 21:10:35 -> 21:37:35 共 **27m00s**。也就是说，188.8 s 只是 warmup，
不是重建耗时。KV cache 引擎总量 **2,028,984 tokens (1.93x 1M)**，graph capture 8 s；
GPUStack `ready_replicas=1`，`/v1/models` 里已出现 `ling-3.3-flash`；网关
`http://10.0.0.203/v1` 的普通 chat smoke 返回 `content="2"`、`reasoning="1+1=2"`。

**分段显存（首轮 0.92 配置，review 核实）**：engine 的 13.13 GiB 只是 PP0；
PP1–PP4 只有约 4.87–4.88 GiB、PP5 只有 **4.58 GiB**。

| PP | 权重 | Available KV | `nvidia-smi` used / total |
|---|---:|---:|---:|
| PP0 | 20.67 GiB | 13.13 GiB | 33,359 / 40,960 MiB |
| PP1 | 29.22 GiB | 4.88 GiB | 40,075 / 40,960 MiB |
| PP2 | 29.23 GiB | 4.87 GiB | 39,963 / 40,960 MiB |
| PP3 | 29.22 GiB | 4.88 GiB | 40,075 / 40,960 MiB |
| PP4 | 29.23 GiB | 4.87 GiB | 39,963 / 40,960 MiB |
| PP5 | 29.52 GiB | **4.58 GiB** | **40,303 / 40,960 MiB** |

按 `nvidia-smi --query-gpu=memory.free` 复核：PP0 7083 MiB；PP1/3 367 MiB、PP2/4 479 MiB、
PP5 **139 MiB**。此前写的 657 MiB 是 `total - used` 的错算（漏了约 518 MiB 驱动保留）。
无论哪次都小于 1 GiB，且 PP5 超过 0.92 名义预算约 2.6 GiB。
新 SM80 prefill 默认 `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512`，
1M 宽度时临时 logits 最大 512 MB；本轮还没改它，见
[review-verify-20261226.md](review-verify-20261226.md)。

### 首轮生产 1M needle（经 GPUStack 网关，Mooncake 接入前）

新随机暗号（不沿用 dev 的 482713），`enable_thinking=false`、`temperature=0`、`max_tokens=64`：

| 深度 | prompt tokens | 回答 | TTF | total |
|---:|---:|---|---:|---:|
| 50% | 949,542 | **719263** | 77.29 s | 77.40 s |
| 10% | 949,550 | **719263** | 77.36 s | 77.46 s |
| 90% | 949,917 | **719263** | 77.36 s | 77.47 s |

生产 3/3 命中；现有模型未受影响：81 DS4.1 8/8、62 Qwen3.8 3/3、93 Qwen4 2/2、
173 GLM-5.4 1/1 仍全部 ready。原始结果在 `evidence/prod_needle_1m.json`。

官网同 prompt 对比（短问答/推理/结构化/图片、30k 与 1M needle）见
[official-compare-20261226.md](official-compare-20261226.md)，
原始输出在 `evidence/official_compare_20261226.json`。

后续的 review 复核、分段显存、长 prefill 排队、重启耗时、temperature=0 确定性
和更细的官网长上下文对比（128k/512k/1M 多深度 + 三条 needle）见
[review-verify-20261226.md](review-verify-20261226.md)。

### Mooncake 共享池接入

首轮上线确认**没有**接 Mooncake；随后已给 model 176 补上共享池：

- 加 `--kv-transfer-config={"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both",`
  `"kv_connector_extra_config":{"save_decode_cache":true,"cache_prefix":"ling33-20261226-v035",`
  `"lookup_timeout_s":15},"kv_load_failure_policy":"recompute"}`。
- 加 env `MOONCAKE_CONFIG_PATH=/root/Models/_gpustack/mooncake-ling33.json`、
  `VLLM_MOONCAKE_LOAD_RECV_THREADS=16`。该 JSON 与 DS4.1/Qwen4/Qwen3.8 的配置相同，
  共用 **同一个大 Mooncake master `10.0.0.218:50061`**（mode dummy、rdma、mlx5_0、
  global_segment_size 64GB）；各模型用各自 `cache_prefix` 隔离，不复用别人的 key。
- 重启后新实例 2594：head `newapi-A100-0038` (10.0.0.101:40053)，sub
  `newapi-A100-0018`、`newapi-A100-0019`、`newapi-A100-0004`、`gpucheck-1-0004`、
  `newapi-A100-0013`；route 115 -> model 176 仍为 `ready_targets=1`、`ready_replicas=1`。
- 启动日志确认 connector 真正创建：`Creating v1 connector with name: MooncakeStoreConnector`、
  `Mooncake store writes 8 objects per block ... ((0, 12),) (store_pp_size=None)`、
  `Started 16 Mooncake KV-load receive thread(s)`。
- 写入证据：startup warmup 后 `KV Transfer metrics` 为 `save_put_count=768`、
  `save_put_total_keys=6144`、`save_put_total_bytes=10,150,871,040`、
  `save_put_failed_keys=0`、`save_put_error_count=0`；26k 请求后再写 2.19GB，失败仍为 0。
  因此已经连接到大池并实际写入。当前只有 1 个副本，没有隔离验证“清本地缓存后从大池命中”
  （`/reset_prefix_cache` 在未开 `VLLM_SERVER_DEV_MODE` 时为 404；`External prefix cache hit rate`
  仍是 0.0%），第二个副本上线时可直接验证跨副本命中。
- **性能副作用**：接入后 1M cold TTF 从 77.3s 变为 **101.53s / 104.49s**（两次不同 salt），
  26k 请求仍 3.85s。额外开销来自 external lookup / save 路径，本次尚未调
  `lookup_async`、`lookup_timeout_s` 等参数；后续若以大池共享为主，需要在有多副本命中后
  再权衡这 ~25s 的 cold miss 代价。原始结果在 `evidence/prod_mooncake_needle.json`。
- GPUStack 缩 0 时旧子容器的 `ling-3.3-flash-19qal-f*` 没被清掉，继续占满了 5 个节点的
  GPU，导致新副本起不来；手工逐台 `docker rm -f` 老容器后重启成功。后续缩容需检查
  subordinate 容器是否残留。

## 限制与后续

1. **1M 冷请求优化后可用**：954,411-token 冷请求 TTF 77.74 s、prefill 12,276.5 tok/s，
   比优化前（2,197.2 s / 434.4）快 28.26×；对 DS4.1 同规模 73.9 s 差约 5.2%，对 12-07 最新
   ~20K tok/s 记录仍约 1.63×。生产已启用 `VLLM_STARTUP_WARMUP_TOKENS=131072`
   （188.8 s）吸收新进程的 ~23 s Triton JIT；**未接 Mooncake 的首轮**三次生产 1M needle
   均 TTF 77.3 s 左右并全部命中。接 Mooncake 后同一档变成 101–115 s（见 Mooncake 节）。
   26,039-token 稀疏路径答案同样正确；视频/多图/tool calling 未做生产实际请求。
2. **只验证了 text + 单图**；视频/多图/Tool calling 的实际请求没跑（parser 配置已启用）。
3. **DSpark 未验证**（缺 draft 权重）；无 MTP 权重，未使用 spec decode。
4. **当前只有验证用的 1 副本，暂不接正式流量、不扩副本**：不可变镜像见上节，不再是 NFS overlay；
   还有 6 台空闲 llm 节点（镜像已预置）。review 复核发现显存余量、1M 长 prefill 排队、约 27–28 分钟
   重建、temperature=0 输出不稳定（官网 6/6 一致、自建 6/6 不一致）等问题，结论见
   [review-verify-20261226.md](review-verify-20261226.md)。
5. 未做 GSM8K/模型精度 eval；只做了小规模 smoke + 长上下文答案。短/long task 的正确性 smoke
   不能替代精度评测。
6. 多轮测试（32k/基本 smoke、优化前 1M、优化后 1M、进一步优化与 needle）完后都已收尾：6 个 `ling33-tp4pp6-r*` 容器已
   `docker rm -f`；6 台 GPUStack worker 的 `maintenance` 已用各自测试前备份恢复为 `enabled=false`，
   `state=ready`；`nvidia-smi` 四张卡都回到 4 MiB used。`mooncake_client` 容器保持原样，没停。
   测试代码 overlay、Triton 缓存，以及 `m:/root/ling33_workers_backup_20261226-142638.json`、
   `m:/root/ling33_workers_backup_1m_20261226.json`、`m:/root/ling33_workers_backup_opt_20261226.json`、
   `m:/root/ling33_workers_backup_opt2_20261226.json`
   都留在原处，方便复跑。优化后各 rank 日志在节点 `/root/ling33_test/logs/optimized_1m_r*.log`。
7. **非阻塞 review 遗留**：SM80 prefill 的 `top_k_per_row_prefill` 不保证旧 fallback 的完全并列
   score tie order（随机合成 237,502 blocks 对拍与生产 1M needle 均未见差异，但并列为退化输入）；
   仓库 CI 仍没有 A100 runner，新 SM80 对拍测试在 CPU CI 会 skip。


第二轮 review 的推送、新镜像、配置应用和 A100 验收结果见
[review-r2-rollout-20261227.md](review-r2-rollout-20261227.md)。
