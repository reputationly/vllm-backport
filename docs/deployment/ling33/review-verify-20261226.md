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
- 我的采样时 PP1–PP4 剩 885–997 MiB、PP5 剩 657 MiB；reviewer 采样时更紧
  （373–485 / 137–145 MiB）。绝对值随请求后的 PyTorch 缓存变化，但都小于 1 GiB。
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
