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


## 6. 为什么 PP3 相对 PP2 只快了 13%（而不是理论上的 ~43%）

### 原因是分区不均衡，瓶颈段和 PP2 一样重

| 分区 | 每段层数 | 最慢段 | needs_relay | 1M 实测 |
| --- | --- | --- | --- | --- |
| `[20,20]`（PP2 默认） | 20/20 | **20** | 否 | 84.9 s ✅ |
| **`8,12,20`（现网 PP3）** | 8/12/20 | **20** | 否 | **73.9 s ✅** |
| `13,14,13`（均衡） | 13/14/13 | **14** | **是** | ❌ 1M 挂死 |
| `14,13,13`（均衡） | 14/13/13 | **14** | **是** | ❌ 1M 挂死 |

`8,12,20` 的最后一段承担 20 层，和 PP2 的每段一样重，pipeline 的加速被这个瓶颈段卡住，
PP3 只剩 chunk 交叠带来的约 13% 收益。理论上均衡分区（最慢 14 层）应快 ~1.43×（≈59 s），
但均衡分区都需要 cross-stage relay，而 relay 路径在 1M 下挂死
（`TimeoutError: RPC call to sample_tokens timed out`），这是本轮两个 bug 之外的**第三个独立问题**。

### 结论

- **当前唯一在 1M 下验证可用的 PP3 分区是 `8,12,20`**（73.9 s / 12,915 tok/s）
- 想要更大的 PP3 收益，必须先修 relay 路径的 1M 挂死
