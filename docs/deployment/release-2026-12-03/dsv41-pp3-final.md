# DSv4.1-Flash PP3 最优稳定部署方案（2026-12-06，实测确认）

## 1. 形态：TP8 × PP3（24 卡 / 6 节点），分区 8,12,20

与现网同构。**不要**用默认均衡分区（会触发 cross-stage relay，与 dspark 等特性互斥）。

## 2. 起动参数（已实测）

```bash
IMG=swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-pp3fix2-20261206
# 正式包由该镜像 + 本轮提交出；本地验证用的就是它

-e VLLM_PP_LAYER_PARTITION=8,12,20
-e VLLM_MAX_STOP_STRINGS=64
-e NCCL_SOCKET_IFNAME=enp131s0f0 -e GLOO_SOCKET_IFNAME=enp131s0f0 -e TP_SOCKET_IFNAME=enp131s0f0
-e NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3 -e NCCL_IB_GID_INDEX=3 -e OMP_NUM_THREADS=8
# Mooncake（可选但推荐）
-e MOONCAKE_CONFIG_PATH=/root/Models/_gpustack/mooncake-deepseek.json
-e VLLM_MOONCAKE_LOAD_RECV_THREADS=16

vllm serve /root/Models/DeepSeek-V4.1-Flash \
  --served-model-name deepseek-v4-1-flash --host 0.0.0.0 --port 8000 \
  --max-model-len 1048576 \
  --kv-cache-dtype nvfp4_ds_mla \
  --kv-cache-memory-bytes 17179869184 \      # 16GB，给 Mooncake 留显存
  --tensor-parallel-size 8 --pipeline-parallel-size 3 --max-num-seqs 16 \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both",
     "kv_connector_extra_config":{"save_decode_cache":true,"cache_prefix":"ds41-pp3-20261206"},
     "kv_load_failure_policy":"recompute"}' \
  --distributed-executor-backend mp --nnodes 6 --node-rank $RANK \
  --master-addr <head-ip> --master-port 40081 --distributed-timeout-seconds 3600
```

**禁止**：`VLLM_DSV41_SM80_TRITON=1`（强制 Triton 回退，慢 4.9 倍）。
**必须**：`cache_prefix`（否则 nvfp4 会命中 fp8 的旧 key）；Mooncake 守护进程 0.3.14。

## 3. 实测数据（同一条 954,429-token prompt，单流）

| 场景 | TTF | 等效吞吐 |
| --- | --- | --- |
| **1M 冷请求（无 Mooncake）** | **73.9 s** | **12,915 tok/s** |
| 1M 冷请求（+Mooncake，16GB KV） | 76.9 s | 12,407 tok/s |
| **重启后同一 prompt（store 读回）** | **6.5 s** | **146,365 tok/s** |
| 现网旧线 PP3 fp8（参照） | 76.4 s | 12,493 tok/s |
| 官方 nightly PP2（参照） | 88.7 s | 11,334 tok/s |

**KV 读回比重算快 11 倍** —— Mooncake 的价值在这次配置下才真正体现（此前 65.5K 读回 10.1s 的异常读数已被这组数据取代）。

## 4. 稳定性

| 项 | 结果 |
| --- | --- |
| 正确性（30 题算术） | **30/30** |
| 并发 8 路 × 64K tokens | **8/8 成功**，wall 34.2 s，单请求 10.8–33.6 s |
| 混合压测 20 分钟（248 load + 246 save） | **0 错误**、health 全程 200、segfault 0、put 失败 0 |
| Mooncake client RSS | 稳定 9.64 GiB |
| 显存占用 | ~20.5–20.8 GiB / 40 GiB（余量充足） |
| KV 可用 | 自动 29.05 GiB；本配置限制为 16 GiB |

## 5. 依赖与回滚

- Mooncake 守护进程需 **0.3.14**（现网仍是 0.3.13.post1，需与 worker 成套升级，回滚时成套退回）
- 回滚：去掉 `--kv-transfer-config` 即回到纯 nvfp4（已验证 73.9 s）；镜像回退到上一版即可
- 本轮修复的两个 PP3 bug：`495a9d9563`（空前置层区间）、`3262f893bd`（write_kv carried state）


## 6. 为什么 PP3 只比 PP2 快 13%（2026-12-06 修订，撤回前一版归因）

> 前一版把原因写成「`8,12,20` 最后一段 20 层是瓶颈」，**这个归因是错的，已撤回**。

### 真实原因：Decoder SWA bounded replay 改变了各段的实际计算量

切点是最后一个 KV 源层（第 20 层）。eager prefill 时第 20 层给全部 token 写 KV，
**第 21–39 层只算每个请求最后一个滑动窗口的 token**。KV 源层是 `[2,8,14,20]`，
indexer 源层是 `[2,8,14,20,24,28,32,36]`。

| 分区 | 各段实际全量层 | 瓶颈 |
| --- | --- | --- |
| `[20,20]`（PP2） | 第 1 段 20 个全量层；第 2 段只有第 20 层全量 | **20** |
| `8,12,20`（现网 PP3） | 第 2 段 8–19 共 12 个全量层（含 8、14 两个 indexer）；第 3 段只有第 20 层全量 | **12** |

从 20 → 12 全量层，理论上 1.5–1.67×，实测只有 1.15×。说明 prefill 并没有完全卡在层计算上，
剩余差距在每步固定开销 / 跨节点 PP 传输 / 调度空泡，需要按段测 GPU 忙闲才能定位。

### 均衡分区为什么反而更慢

replay 的前提是「持有第 20 层的那一段必须同时持有它之后的所有层」(`model.py:1641`)。
`13,14,13`、`14,13,13` 都不满足 → **replay 全部关闭** → 第 21–39 层（含 24/28/32/36
四个 indexer 层）都要对全部 1M token 计算，全量层从 21 个变成 40 个。
再叠加 relay 与 `kv_transfer_config` / `speculative_config` 硬互斥（`model.py:884`），
均衡分区在生产上不可行。**「修 relay 就能拿 43%」的结论撤回。**

### 正确的方向：`8,6,26`

两个切点 8 和 14 都是 KV 源层，`needs_relay=False`；第 3 段覆盖 14–39，含第 20 层及其后所有层，
**replay 保持开启**。

| 段 | `8,12,20` | `8,6,26` |
| --- | --- | --- |
| 1 | 0–7 | 0–7 |
| 2 | 8–19（12 个全量层，瓶颈） | 8–13（6 个全量层） |
| 3 | 20 + replay | 14–19（6）+ 20 + replay |

第 3 段相当于原第 2 段去掉 8–13、加上第 20 层与 replay，不比原瓶颈段重。
唯一风险是显存：第 3 段要放 26 层权重 + lm_head，且 KV 块数由最重的 rank 决定。
