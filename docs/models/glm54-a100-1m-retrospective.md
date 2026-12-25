# GLM-5.4 A100 1M 冷请求优化：结项总结

日期：2026-12-25  
状态：**终止（未达到 60 秒目标）**

## 1. 结论

GLM-5.4 在 6 节点 × 4 卡 A100（24 张）上可以装下 1M 上下文，但当前 SM80 回退实现无法把 1M 冷请求的 TTFT 做到可接受水平。

- NVFP4 KV 已解决容量问题：24 卡、`gpu_memory_utilization=0.95` 时 KV 容量为 **1,078,670 tokens**，1M 并发 **1.03x**，不需要 CPU offload。
- 但 NVFP4 在 A100 上只能做软件解码；1M 预填充是计算瓶颈，容量已不是主问题。
- 唯一完整跑通的 1M 冷请求用了 **CPU 权重 offload**，TTFT **3331.75 秒（55.5 分钟）**。
- 去掉 CPU offload 后，1M 请求 15 分 43 秒只完成 **69.24%** 的预填充、没有首字；按当时速度外推全程约 **25–30 分钟**（未完整实测）。
- 100K 同配置冷请求实测 **TTFT 83.39 秒**，远高于 DeepSeek V4.1 Flash 1214 的 45 秒量级。
- 用户决定：**停止该模型的 1M 优化，不再继续投入**。

## 2. 当前生产状态

模型 175 已回滚到原线上配置并保持运行，未因本报告下线：

- 实例：`glm-5.4-nvfp4-a100-ihf4v`
- `replicas=1`、`ready_replicas=1`、状态 `RUNNING`
- `--max-model-len=8192`
- `--kv-cache-dtype=bfloat16`
- 6 节点 × 4 卡 A100，TP8 / PP3
- 当前运行的是原 BF16 KV 方案；没有任何 1M 配置在线上

如要彻底下线/删除模型 175，需另行执行。

## 3. 分支与代码

工作树：`/Users/reputationly/Desktop/code/api/vllm-glm54-a100`  
分支：`glm54-a100`（已推送 `origin/glm54-a100`）

提交：

- `eb9c9caf24` — feat(glm54): add SM80/A100 support and nvfp4_ds_mla KV cache
- `cc0825a0b2` — perf(glm54/a100): stop over-splitting prefill MQA logits rows（未观察到显著收益）
- `fb4807612b` — perf(glm54/a100): tune Triton sparse MLA prefill launch geometry（1.47x，保留）

关键新增/改造源码：

- `vllm/v1/attention/backends/mla/triton_mla_sparse.py`
- `vllm/v1/attention/ops/triton_mla_sparse.py`
- `vllm/v1/attention/ops/mqa_logits_triton.py`
- `vllm/model_executor/models/config.py`
- `vllm/models/glm_loop/nvidia/attention.py`
- `vllm/v1/attention/backends/mla/indexer.py`

## 4. 硬件与基线

- 6 节点 × 4 × NVIDIA A100-PCIE-40GB（40GB，SM80）
- TP8 × PP3，`VLLM_PP_LAYER_PARTITION=26,56,24`
- GLM-5.4 NVFP4 权重，MTP 3 draft tokens，`max_num_batched_tokens=8192`

### KV 容量实测

| 配置 | KV 容量 | 1M 最大并发 | 说明 |
|---|---:|---:|---|
| BF16 KV，8K，0.92 util | 174,008 tokens | — | 只能支持约十几万上下文 |
| NVFP4 KV，8K，0.92 util | 535,795 tokens | — | 16,809 blocks，10.23 GiB |
| NVFP4 KV，1M，0.95 util | 1,078,670 tokens | 1.03x | 17,384 blocks，10.58 GiB，无需 offload |
| NVFP4 KV，1M，0.92 util + 12GB/GPU CPU offload | 2,138,849 tokens | 2.04x | 34,470 blocks，20.97 GiB，每卡 offload 12.27 GiB |

### 完整 1M 冷请求（CPU offload 方案）

- 配置：`max_model_len=1M`、`nvfp4_ds_mla`、`--cpu-offload-gb=12`、`--offload-backend=uva`
- 输入：1,048,012 tokens
- 输出：16 tokens
- **TTFT：3331.75475 秒（55.53 分钟）**
- 总耗时：3337.64 秒
- 成功 1 / 失败 0
- Prefix cache hit rate：0.0%
- TPOT：387.62 ms
- MTP 接受长度：2.67

### 无 offload 1M（未完成）

- `max_model_len=1M`、0.95 util、无 CPU offload
- 15 分 43 秒时 KV usage 69.24%，无首字，测试中止
- 按当时进展外推全程约 25–30 分钟
- 之后仅做了 kernel 微调（1.47x），没有再做 1M 端到端复测

## 5. 100K profile 结果

无 offload、100K 冷请求实测：

- TTFT：83.39 秒
- 输入：100,012 tokens
- 输出：16 tokens
- 总耗时：83.78 秒
- TPOT：25.57 ms

torch profiler（单次 100K 运行，按 PP 阶段）：

| 指标 | PP0 | PP1 | PP2 |
|---|---:|---:|---:|
| 总 kernel 时间（含 NCCL） | 85.0 s | 84.8 s | 60.9 s |
| 非 NCCL 计算 | 33.0 s | 60.3 s | 31.3 s |
| NCCL 时间 | 52.0 s | 24.5 s | 29.6 s |

PP1（56 层，最大 stage）的 60.3 s 计算主要由：

- `_triton_mla_sparse_fwd_kernel`：**40.94 s**
- TP AllReduce：17.95 s
- `_fp8_mqa_logits_kernel`：7.83 s
- Marlin MoE：4.01 s
- 其他 GEMM / elementwise：余下部分

结论：**第一瓶颈是 SM80 sparse MLA 的 NVFP4 解码与 attention 计算，第二是 TP 通信与 PP 阶段负载不均衡；indexer 只占约 8 秒/100K。**

## 6. 做过的优化尝试

### 6.1 Triton sparse MLA kernel 调参（保留）

对 8192-token、topk=2048、8 heads 的代表性微基准：

- 旧配置：`block_n=32, num_warps=4` → **69.2 ms**
- 新配置：`block_n=64, num_warps=8` → **46.6 ms**
- 约 **1.47x** 提速，输出与旧配置完全一致
- 已作为默认值提交（`fb4807612b`）

无效或失败的尝试：

- `BLOCK_N=128`（即使 `block_h=8`）仍超 shared memory（要求约 271KB > 166KB 上限）
- 转置布局（keys 作为 MMA M、heads 作为 N）约 49 ms，反而更慢，已放弃
- scale 广播优化约慢 2%，已回退

### 6.2 解码开销拆解

同一 kernel、相同 tokens/indices：

- NVFP4 KV：**46.6 ms**
- BF16 KV：**18.27 ms**

即约 **2.5x** 来自 A100 上软件解码 NVFP4 record（无原生 FP4/FP8 指令）。

预解码 100K 行只用了 **0.227 ms**，但 1M 需要约 **1.15GB BF16 缓冲**；当前 1M 配置只剩约 **0.32GB** KV 余量，未接入端到端。后续方向是局部预解码 / 按块共享解码，而不是全量 mirror。

### 6.3 PP4 32 卡测试（已阻塞）

- 目标：`VLLM_PP_LAYER_PARTITION=26,28,28,24`，8 节点 / 32 卡
- 多次重试，确认 `gpu_selector.gpus_per_replica=32`，并修复了 PP3→PP4 参数更新问题
- 结果：有 2 个节点在 NCCL rank init 后停在约 425MB 显存、没有加载权重；其余节点等待，超过 7 分钟仍无进展，最终 Gloo peer closed
- 不是简单加载慢；尚未定位是 PP4 代码还是 GPUStack 分布式启动问题
- 已放弃该路径

### 6.4 其他尝试的结论

- BF16 KV：sparse kernel 快约 2.5x，但 24 卡 KV 容量只有 174,008 tokens，不能支持 1M
- `int8_per_token_head` KV：当前只由 dense `TRITON_ATTN` 支持，`TRITON_MLA_SPARSE` 不接受；即使实现，容量估算也只有约 60 万 token，仍装不下 1M
- `OffloadingConnector` KV offload：只扩展 prefix cache，不能为单条冷 1M 请求提供 active KV
- HiSparse：GLM Loop 明确拒绝，且不支持 PP3
- CPU 权重 offload：能解决容量，但 UVA 读取使 1M TTFT 达到 55.5 分钟，不可接受
- `--enable-dbo`：GLM 明确不支持

## 7. 与 DeepSeek V4.1 Flash 1214 的差距

参考现网 DeepSeek V4.1 Flash 1214（6×4 A100，TP8/PP3）：

- `--kv-cache-dtype=nvfp4_ds_mla`
- `--max-model-len=1048576`
- `--block-size=128`
- `--max-num-batched-tokens=8192`
- `--pipeline-parallel-size=3`
- `VLLM_MQA_PREFILL_GROUP=6`
- 有 SM80 DeepSeek V4.1 ampere 专用 CuTeDSL 内核（MXFP4 mqa_logits / sparse_mla / topk）
- KV 容量约 1,434,937 tokens；实测 1M 冷 TTFT 约 45.6 秒
- 没有开启 CPU 权重 offload；Mooncake 仅用于 prefix cache

GLM 目前缺少对应的高性能 SM80 sparse MLA / 分组 MQA 内核，且 A100 上要软件模拟 NVFP4 与 FP8 解码。这是 TTFT 差距的根本原因，不能靠调配置解决。

## 8. 如果以后重新启动这个项目，建议顺序

1. **NVFP4 局部预解码 / K tile 共享**：先解决 1.15GB buffer 的显存预算（关闭 MTP、提高显存利用率、压 indexer，或分块解码），目标把 NVFP4 解码的 2.5x 开销降到接近 BF16。
2. **排查 PP4 32 卡死锁**：若可解决，中间 stage 的 56 层瓶颈可降到 28 层。
3. **移植 DeepSeek Ampere CuTeDSL 的 mqa_logits / sparse_mla / topk**，适配 GLM 的 352B NVFP4 record；这需要大幅改 kernel。
4. **MXFP4 indexer cache + 分组 prefill MQA logits**：indexer KV 132B→68B/token，同时利用 DeepSeek ampere `mqa_logits` 的 32 heads × 128 dim 几何。
5. 任何 kernel 变更后重新跑 1M 冷 TTFT 和 84 题 low reasoning 质量回归。

## 9. 清理记录与留存

2026-12-25 决定放弃后已做环境清理：

- 已删除的测试运行环境：
  - `/root/Models/_images/glm54_a100_branch`（SM80 A100 分支测试 overlay）
  - `/root/Models/_images/prof_glm54_100k/`（100K profiler traces）
  - `/root/Models/_images/bench_*.py`、`old_triton_mla_sparse.py` 等临时微基准
  - `/root/Models/_images/glm54_a100_1m_offload_*` 等测试配置/日志/结果文件
  - 不再保留 0004、0038 等额外测试节点的占用
- 保留的生产环境：
  - 模型 175 的 6 节点 A100 部署
  - `/root/Models/_images/glm54_patched`（当前生产 BF16 8K 使用的 overlay）
  - 模型数据和基础镜像
- Git 分支 `glm54-a100` 保留（包含本报告及所有提交），已推送到 `origin/glm54-a100`；工作区后续切换到主干 `master`。

## 10. 最终状态

- **结论：放弃 GLM-5.4 A100 的 1M 优化，未达成 60 秒目标。**
- 代码和实验记录保留在分支及上述路径，便于后续复查。
- 生产模型 175 以原 BF16 KV + 8K 运行；未删除、未下线。
