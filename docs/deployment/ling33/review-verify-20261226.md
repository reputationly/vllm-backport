# Ling 3.3 A100 上线后 review 复核（2026-12-26 晚）

## 结论

另一份 review 的**前 3 条是接入正式流量前必须处理的问题**；FP8 残留和“A100 用例没有真跑”
也成立；temperature=0 的波动比“普通浮点抖动”更严重：同一 prompt 在我们的服务上 6 次得到
6 种输出，而官网 6 次 token 序列完全一致。**当前仍不应接正式流量或扩副本。**

本轮没有改生产启动参数、没有重启当前实例。只补了测试和证据；另外把代码里剩余的
DeepSeek V3.2 FP8 KV view 也补了 `keeps_raw_kv_bytes` 守卫（待重建镜像才进生产）。

## 1. 显存余量：成立，且文档之前只写了 PP0

我从当前实例六个 PP worker 的日志和 `nvidia-smi` 重新取数：

| PP | 权重 | Available KV | `nvidia-smi` used / total |
|---|---:|---:|---:|
| PP0 | 20.67 GiB | 13.13 GiB | 33,359 / 40,960 MiB |
| PP1 | 29.22 GiB | 4.88 GiB | 40,075 / 40,960 MiB |
| PP2 | 29.23 GiB | 4.87 GiB | 39,963 / 40,960 MiB |
| PP3 | 29.22 GiB | 4.88 GiB | 40,075 / 40,960 MiB |
| PP4 | 29.23 GiB | 4.87 GiB | 39,963 / 40,960 MiB |
| PP5 | 29.52 GiB | **4.58 GiB** | **40,303 / 40,960 MiB** |

- 只报 `GPU KV cache size: 2,028,984 tokens` 和 PP0 的 `Available KV cache memory: 13.13 GiB`
  会掩盖 PP5 的瓶颈；真正最紧的是 PP5，只有 4.58 GiB。
- reviewer 的 `memory.free` 数字才是对的。我后来直接查 `nvidia-smi --query-gpu=memory.free`：
  PP0 7083 MiB；PP1/3 367 MiB、PP2/4 479 MiB、PP5 **139 MiB**。之前写的“657 MiB”是
  `total - used` 的错算，漏掉了驱动保留的约 518 MiB；实际可用余量比 1 GiB 更小。
- 0.92 的比例在 40,960 MiB 卡上是 37,683 MiB 预算，而 PP1–PP5 实际约 39,963–40,303 MiB，
  超预算约 2.3–2.6 GiB；说明分配/保留的缓存没有完全回给 nvidia-smi。
- 新 SM80 prefill 的 `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` 默认仍是 512（`vllm/envs.py`），
  `csa_prefill_sm80.py:147` 按它决定每个 chunk 的行数，1M 宽度下最大临时 logits 是 512 MB。
  这是显存余量紧的一个**可调候选**，还没有证据证明它是唯一原因；需要降到 64/128 MB 后实测
  peak 和 1M TTF。PP 重切层是另一个可选方向（PP0 比 PP5 少约 8.8 GiB 权重），本轮没做。

## 2. 长 prefill 会堵住短请求：成立，已线上复现

- 当前 model 176 没有 `--long-prefill-token-threshold`（默认 0）；scheduler 先排 running
  请求，在只有一个 1M 请求运行且 threshold=0 时，它每步可以吃满 8192 的 batched-token 预算，
  后到的短请求没有位置。
- 线上实测（同一个网关）：
  - 单独短请求 `只回复 OK`：**0.60 s** 返回。
  - 1M 请求开始 **2 s** 后发短请求：0.60 s；此时长请求还在 Mooncake lookup，尚未开始占卡。
  - 1M 请求开始 **45 s** 后发短请求：**64.59 s** 才返回；该 1M 请求 TTF 109.42 s。
- 所以 reviewer 的方向是对的；数值取决于在哪个阶段插入。设 `2048` 后再做长短混跑验证，
  是合理且低风险的修复候选。

## 3. 重建约 28 分钟不可用，Triton 缓存没持久化：成立

- 首轮从容器首次日志 19:49:43 到 http 端口可用 20:18:04：**28m21s**；该时段包含
  权重加载、约 13 分钟冷 Triton 编译、188.8 s 的 `VLLM_STARTUP_WARMUP_TOKENS` 预热。
  Mooncake 那次重启从 21:10:35 到 21:37:35：**27m00s**。上线文字只突出 188.8 s 会误导。
- 当前容器 env **没有** `TRITON_CACHE_DIR`；`/root/.triton` 有 1,784 个文件、约 91 MB，
  重建容器后不会留下。`/var/lib/gpustack` 是持久卷，里面已有 `/var/lib/gpustack/cache/triton`
  但本实例没有使用它。设置 `TRITON_CACHE_DIR=/var/lib/gpustack/cache/triton` 后还需要一次
  完整重启来确认第二次重建能真正跳过编译。

## 4. temperature=0 输出不稳定：成立，而且官网没有同样现象

同一 prompt 连续 6 次，`temperature=0`、`enable_thinking=false`、返回真实 logprobs：

| prompt | 官网 | 自建 |
|---|---|---|
| `9.11 vs 9.9`（4 tokens） | 6/6 token 序列相同；first-token logprob 完全相同 | 6/6 token 序列相同，但 6 种 logprob 序列；first-token logprob -0.00020 ~ -0.00106 |
| `用三句话解释前缀缓存`（70–79 tokens） | 6/6 完全相同（79 tokens） | **6/6 输出各不相同**（70–79 tokens）；first-token logprob -0.2143 ~ -0.1452 |

官网短 prompt 的 top logprob 有极小到 0.005 的数值差，但 token 序列保持不变；我们不仅
logprob 变，三句话任务直接生成 6 种答案。该 prompt 不走新 CSA 选块路径，复现也支持
“不是新 kernel 单独引起”的判断。**没有做 GSM8K 等精度评测，不能判定是多严重的质量损失；
但它是真实的与官网的差异，接流量前应查清。**

## 5. 剩余的 FP8 KV view：成立，已补代码但未重建镜像

- `vllm/models/deepseek_v32/attention.py` 的 `_fp8_kv_needs_view` 和
  `vllm/models/deepseek_v32/amd/rocm.py` 都只看 `fp8_attention`/`kv_cache_dtype`，
  没有读 `self.impl.keeps_raw_kv_bytes`。因此 `TRITON_MLA_SPARSE` 的注释说会跳过、实际没跳过。
- 已在工作树补上两处 `and not getattr(self.impl, "keeps_raw_kv_bytes", False)`；Ling 自己的
  路径不受影响（`auto` KV），当前 image 仍是旧代码，需要后续重建才会带上。
- 文档之前“fp8 view 跳过”的说法应限定为通用 `MLAAttention`；V3.2 的 custom attention 修完才算闭环。

## 6. “30 passed, 29 skipped” 没跑 A100：成立，现已补跑

- CPU 上的 4 个 SM80 对拍用例确实是 skip；但 review 后我在一台空闲 A100 上直接用了
  生产镜像 `arm64-sm80-v035-20261226-1119-92021469` 和只读 NFS 测试文件运行：
  **`4 passed, 2 warnings in 29.87s`**（容器总耗时 36.6 s）。
- 原始输出在 `evidence/a100_sm80_test_20261226.txt`；本轮新增数据在
  `evidence/review_verify_20261226.json`。这能证明这 4 个用例会执行并通过，不能替代
  GSM8K/长上下文精度评测。

## 7. 官网 vs 自建长上下文的更细补测

同一条生成 prompt，temperature=0、enable_thinking=false；两边 prompt_tokens 完全一致：

| prompt tokens | needle 深度 | 官网 TTF / total | 自建 TTF / total | 结果 |
|---:|---:|---:|---:|---|
| 30,521 | 50% | 2.12 / 2.39 s | 4.15 / 4.32 s | 都命中 831427 |
| 130,884 | 50% | 7.00 / 7.18 s | 12.79 / 12.95 s | 都命中 831427 |
| 523,261 | 50% | 29.23 / 29.74 s | 51.21 / 51.36 s | 都命中 831427 |
| 1,022,481 | 10% | 56.19 / 56.61 s | 113.11 / 113.24 s | 都命中 831427 |
| 1,022,769 | 50% | 58.13 / 58.50 s | 115.05 / 115.16 s | 都命中 831427 |
| 1,022,335 | 90% | 56.36 / 56.69 s | 113.14 / 113.28 s | 都命中 831427 |
| 963,831 | 三条命中 10/50/90% | 52.46 / 52.98 s | 103.93 / 104.48 s | 都完整按顺序回答 `314159,271828,161803` |

- 长上下文 recall：本批 **7/7 组都正确**；1M 里 10/50/90% 三个深度、三个不同长度、
  以及三条同时检索都没有看到质量差异。自建 1M 用 Mooncake 后的 TTF 约 113–115 s；
  官网约 56–58 s（约 1.9–2.0×），中短档也维持约 1.8–2.0×。
- 官网与自建上下文上限都是 1,048,576；同构造 prompt 在 1,053,393 tokens 时官网拒绝，
  缩到 1,022,769 后两边通过。
- 这些只是随机背景 needle；不等于通用长文理解/聚合质量。且自建这 7 组都只有一次样本，
  temperature=0 的复现性问题仍未解决。

## 建议顺序（我同意 reviewer，但应一次改完再重启）

1. 一次性加：`--long-prefill-token-threshold=2048`、
   `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`（先128，再视峰值试64）、
   `TRITON_CACHE_DIR=/var/lib/gpustack/cache/triton`。
2. 重启后测：PP5 的峰值显存、1M TTF、2 路约 950k–1M 并发、1M+短请求混跑。
   当前 KV 池 2,028,984 tokens（1.93×1M），两条完整 1M 不可能同时驻留，需要看排队行为。
3. 在 A100 跑完整 SM80 用例与至少一组 GSM8K/长文精度；查清 temperature=0 输出波动来源，
   再决定是否可接正式流量。
4. 重建镜像带上已补的 DeepSeek V3.2 FP8 guard；更正文档的分段显存、重启总耗时和
   “30 passed”不代表 A100 的错误表述。

## 修复进展（本地，尚未 push；线上参数还没改）

### 1. 显存：按第二轮 review 改为只用环境变量（撤回代码封顶）

第一版代码曾在 `csa_prefill_sm80` 里另加 128 MiB 硬上限，但 review 指出它与
`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` 重复（以后显式设 512 也会被悄悄忽略），且这次只需
改 env、不该为内存热修重建镜像。**该代码改动已撤回；当前本地树没有 csa_prefill_sm80
的改动。** 保留 `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` 作为重启参数。

在同一台空闲 A100、同一个 `bench_new_prefill.py` 形状（prefix 940000，rows 8192，
blocks 237048）实测：

| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | 该 indexer 调用 | `torch.cuda.max_memory_allocated` |
|---:|---:|---:|
| 512 | 0.178 s | 1.29 GiB |
| 128 | 0.202 s | 0.53 GiB |
| 64 | 0.224 s | 0.40 GiB |

128 MiB 省约 **0.76 GiB** allocator peak，score kernel +24 ms（这个数字本身对
77 s 的 1M E2E 是可忽略的）；64 MiB 只再省 0.13 GiB，却再慢 22 ms。原始数据在
`evidence/sparse_logits_mb_bench_20261226.txt`。若临时 allocator 的真实回水量接近
0.76 GiB，PP5 的 139 MiB `memory.free` 约回到 0.9 GiB，仍可能不到 reviewer 建议的
验收线 1 GiB；64 MiB（峰值 0.40 GiB）约可回到 1.05 GiB。用 128 还是 64 应以重启后
实测 `memory.free` 为准；128 不够就试 64，再不够才降 `gpu_memory_utilization=0.90`
（KV 约少 17%）。

### 2. 配置级修复（待评审后一次性改 GPUStack）

- `backend_parameters` 加 `--long-prefill-token-threshold=2048` **和**
  `--long-prefill-token-threshold-adaptive`。单条 1M 请求的 8192 预算不会受影响；
  两条 1M 同时跑时按请求数平分（每步 2048+2048，而不是只到 4096）；混跑时还要测
  1M 请求自身的 TTF。
- env 加 `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`（可试 64，见上）。
- env 加 `TRITON_CACHE_DIR=/var/lib/gpustack/cache/triton`。实际检查当前六个节点只有
  4 个有这个目录（0018、0013 没有），不能假设都存在；换节点后缓存不会跟去。
  缓存位置与分发方案见文末“第二轮 review：Triton 缓存 / Mooncake”。

这些只改 GPUStack model 176 的参数，不需要改模型代码；应用它们需要一次重启。
重启后的验收：PP5 峰值显存、1M 单请求 TTF、1M + 短请求混跑、2 路约 950k–1M 并发。

### 3. temperature=0 不确定性的进一步定位

- 不是请求 seed 引起的：不加 logprobs、`seed=0` 各 6 次仍得到 6 种输出；
  `temperature=0` 的采样路径是 `gumbel_noised_argmax` 的 plain argmax 分支。
- 不是 Ling 新 CSA prefill 单独引起的（该短 prompt 走 dense 分支）。我曾在同一网关
  对 DS4.1/Qwen4 各跑 3 次看到 3 种输出，但 review 指出这不足以定因：DS4.1 有 8 副本
  且开 DSpark、Qwen4 有 2 副本，请求可能落到不同实例/混批；DS4.1 的 3 次输出长度
  93/14/23 字符，还可能被 thinking 吃完 `max_tokens=200`。因此这批观测只能算线索，
  **不能**证明“这是通用 A100 栈现象”。需要固定单个实例、相同 batch 条件并逐层比较。
- 官网 6/6 token 序列一致，故它仍是一个**与官网差异**。`VLLM_BATCH_INVARIANT`
  需要 compute capability ≥9.0（且不适用于当前量化 Marlin 路径），在 A100 上不能
  直接打开。
- 根因还未隔离到具体 kernel。逐参数重启 A/B 成本高，优先在测试实例上把同一短
  prompt 跑两次、逐层比较 hidden state/logits，找第一个出现差异的层；MoE token
  排序的原子操作顺序不固定，优先查。在此之前不应宣称“已修”。
- 这一项主要是**复现性/质量评测**问题，不是显存或 OOM；短时建议保留
  temperature=0 的多跑分布作为评测指标，别用单次输出判断质量，并补 GSM8K 等精度。

### 4. FP8 与测试

- DeepSeek V3.2 的两处 `keeps_raw_kv_bytes` guard 已在代码里（本轮之前提交
  `b2cc509c1a`）；本轮没有新的 FP8 改动。
- 按 review 补了 `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1` 的 A100 用例，让 16 行、
  100004 blocks 的 prefill 真正拆成多个 row chunk；**5 个 A100 用例全部通过**
  （20.35 s；`evidence/a100_sm80_test_20261226_with1mb.txt`）。此前 4 个用例都在小
  shape 上，不足以覆盖分批打分；CPU CI 仍然只会 skip。

## 第二轮 review：Triton 缓存位置 / Mooncake 配置

### A. 其他活跃副本没有在用 NFS 或持久卷里的 Triton 缓存

- 四个活跃模型 81 DS4.1、62 Qwen3.8、93 Qwen4、176 Ling 的 GPUStack `env` 都没有
  `TRITON_CACHE_DIR`；容器只注入了 `VLLM_CACHE_ROOT=/var/lib/gpustack/cache/vllm`。
  `/var/lib/gpustack/cache/triton` 在各个节点上是**旧运行留下的目录**，不是当前实例写的：
  - DS4.1（容器 12-24 创建）：该目录 mtime 12-11 14:38、542 MB；`/root/.triton`
    12-24 14:58、404 KB。
  - Qwen3.8：该目录 mtime 12-11 08:35、3.3 GB；`/root/.triton` 12-24 07:34、67 MB。
  - Qwen4：该目录不存在；`/root/.triton` 12-24 07:17、66 MB。
  - Ling：该目录六节点里有四个（0018、0013 没有），且 mtime 是 12-12；当前缓存都在
    `/root/.triton`（12-26 21:10 起，89–92 MB）。`VLLM_CACHE_ROOT` 没把 Triton 重定向
    过来，因为本项目 `compilation_config.mode=0`，torch.compile 缓存未开；只有 compile
    缓存开启时 vLLM 才会把 `TRITON_CACHE_DIR` 指到 `VLLM_CACHE_ROOT` 下面。
  - 仓库里唯一显式设 `TRITON_CACHE_DIR` 的是 `docs/deployment/glm53/gpustack-model.json`
    的未运行 112/75 号模型，值也是**本地** `/var/lib/gpustack/cache/triton`。没有活跃
    生产副本使用 NFS 或共享缓存。
- 所以没有“其他副本放 NFS”的先例；反而它们都在重建后丢掉 Triton 缓存（各自 `/root/.triton`
  只有几十到几百 MB、mtime 是容器创建时间）。

### B. 为什么不建议把运行时 TRITON_CACHE_DIR 放到共享 NFS

1. **已有实测**：`docs/deployment/a100-token-capacity-analysis.md` §4.1 里，5 个
   TP2×PP4 实例（40 个 rank）共写一份 NFS Triton 缓存，2 个实例在第一轮就
   `OSError: [Errno 116] Stale file handle`（在 Triton kernel 启动处），EngineCore 挂掉。
   缓存是 1.9 GB / 40,080 个文件的元数据密集负载：NFS 写 8.5× 慢、读 10× 慢；
   把 1.9 GB/4 万文件 `cp -r` 到本地也要 191 s。
2. **并发写入语义**：Triton 3.8 的 `FileCacheManager` 先把每个 kernel 写进
   `cache_dir/<hash>/tmp.pid_<pid>_<uuid>/`，再 `os.replace(temp_path, filepath)`。
   原子 rename 使读者不会看到半文件；同 key 内容按源码 hash 决定，正常应一致，所以
   “同时写坏同一个文件”不是最主要的担心。但它**没有跨进程锁**（`lock_path` 只是属性），
   多个节点/副本会重复编译、互相改名/覆盖，带来大量小文件 stat/create/rename；
   NFS 的上述 ESTALE、慢 8–10× 才是要避免的。
3. **可行方案（推荐）**：
   - 运行时仍用每节点本地持久卷：`TRITON_CACHE_DIR=/var/lib/gpustack/cache/triton`。
     缺目录的节点让容器创建；这个目录是节点本地，跨实例会保留。
   - 解决“换节点”用**分发**而不是共享写：在六个现有节点首次编好后，把约 91 MB /
     1,784 个文件打成一个 tar 放 NFS 暂存，再分别解压到每个候选节点自己的
     `/var/lib/gpustack` 本地卷（或提前把六节点用 label/worker_selector 钉住）。
     运行时没有 NFS 写；NFS 只做冷备份种子。多副本各自写各自节点，也不会相互脏写。
   - 如一定要用 NFS：必须让每个节点写自己的子目录（例如按 `VLLM_HOST_IP`/主机名路径），
     不能用同一个 `TRITON_CACHE_DIR` 目录；还要验证 NFS 元数据性能。单个 GPUStack
     model `env` 是否会展开 `$HOSTNAME` 没找到先例，当前不建议走这条路。
- 结论：**不要把 TRITON_CACHE_DIR 直接指向共享 NFS**。我会按“节点本地卷 + NFS 只读
  种子分发/固定候选节点”方案写进重启清单；`0018`/`0013` 缺目录也要补建。

### C. Mooncake 不能去掉：其他模型的配置与可优化项

| 模型 | Mooncake extra config | retention env | load recv threads | long prefill |
|---|---|---|---:|---|
| 81 DS4.1 | save=true, lookup_timeout=15 | **32768** | 16 | **2048** |
| 62 Qwen3.8 | save=true, timeout=15, async, prefetch8, ttl60 | 未设 | 8 | 未设 |
| 93 Qwen4 | save=true, timeout=15, async, prefetch8, ttl60 | 未设 | 8 | 未设 |
| 176 Ling | save=true, timeout=15 | 未设 | 16 | 未设 |

（所有四个模型都用同一个 master `10.0.0.218:50061` / `MooncakeStoreConnector` /
`kv_both` / `kv_load_failure_policy=recompute`；各自的 `cache_prefix` 不同。）

**代码路径确认**：`MooncakeStoreScheduler.__init__` 和 worker 在
`save_decode_cache && has_mamba_layers && prefix_cache_retention_interval == 0` 时会把
Ling 的 retention 改成 `block_size`（本环境自动 block=1024）。这会把 KDA 状态检查点
从默认的“只留语义边界”变成每 1024 token 保留/写入，和 reviewer 的怀疑一致；但还没有
A/B 数值。日志里 1M 请求的 lookup 只有 0.1–1.9 s（170k keys），而 save_put 统计是
GB 级、每次几十–上百 ms、计数数百到上千，说明 24 s 代价更可能落在保存/KDA 检查点，
不是 lookup。

**可优化的配置（保持 Mooncake 连接，不删 `kv-transfer-config`）**：

1. 先试 `save_decode_cache=false`（仍用 `kv_both`，Mooncake 仍然启用）。代码中
   `can_process_cached = not is_consumer or save_decode_cache` 对 `kv_both` 仍为 true，
   所以 **prefill/prompt KV 仍会保存与加载**；只有 decode token 的保存被跳过，并且不会触发
   上面的 `prefix_cache_retention_interval=1024` 改写。对单副本先用这个 A/B 看 1M TTF
   能否回到 ~77 s、写入量减少多少。
2. 若必须保留 decode 保存：显式设 `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=32768`
   （和 DS4.1 一致）。它是正数，Mooncake 不会再强制成 1024，KDA 检查点/状态写入应大减；
   代价是外部可复用边界变粗（32k 一档），命中长度/正确性要测。
3. 向 Qwen3.8/Qwen4 对齐：`lookup_async=true, lookup_prefetch_limit=8,
   lookup_prefetch_ttl_s=60`，并考虑 `VLLM_MOONCAKE_LOAD_RECV_THREADS=8`。它能隐藏
   lookup 等待、少线程占 CPU；但我们这轮 lookup 本身不是 24 s 主因，先做 1/2 再考虑。
4. 目前外部缓存命中 0、所以“池加载正确性”未验证；这需要相同 prompt 在重启后/第二副本
   再测，不能把“已接入”当作收益证据。当前占用共享池的问题，优先通过 1/2 的写入量
   控制解决，而不是删除 Mooncake。

### D. 重启清单（更新版，仍待评审，不直接执行）

1. `--long-prefill-token-threshold=2048` + `--long-prefill-token-threshold-adaptive`。
2. `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`（若 PP5 验收达不到 1 GiB，再试 64，或降到
   `gpu_memory_utilization=0.90`）。
3. `TRITON_CACHE_DIR=/var/lib/gpustack/cache/triton`，先补两节点缺的目录；运行时本地
   卷，另做缓存分发/节点固定。
4. **保留 Mooncake**：下一轮 A/B 先 `save_decode_cache=false`；若 TTF 恢复且仍能保存/
   命中 prompt KV，再决定长期是保留 false 还是用 `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=32768`
   保留 decode 保存。异步查找设置可随后加。
5. 重启后按顺序：单路 1M → 2 路 1M/约950k → 1M+短请求混跑 → 每 stage memory.free；
   再做一次换节点重启，验证 Triton 缓存；A100 对拍 5 用例已通过，仍需 GSM8K/精度。
