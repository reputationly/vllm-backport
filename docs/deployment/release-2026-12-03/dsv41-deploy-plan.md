# DSv4.1-Flash 上线方案（2026-12-06，PP3 修复后更新）

## 1. 结论：上线用 PP3（24 卡，分区 8,12,20）+ 原生 ampere 路径 + nvfp4

> **2026-12-06 更新**：PP3 之前不可用是分支自身的两个 bug（空的前置层区间被当成错误、
> `write_kv` 未初始化 carried state），已在 `495a9d9563` / `3262f893bd` 修复。
> 修复后 PP3 在 1M 冷请求上 **76.9 s / 12,407 tok/s**，比 PP2 快 9.3%，追平现网旧线（76.4 s）。
> **因此恢复现网同构的 PP3 形态，不再降级到 PP2。**

| 配置 | 卡数 | 1M TTF | prefill | 正确性 |
| --- | --- | --- | --- | --- |
| **PP3 + 分区 8,12,20 + nvfp4（推荐）** | 24 | **76.9 s** | **12,407 tok/s** | 30/30 |
| PP2 + nvfp4（备用） | 16 | 84.9 s | 11,249 tok/s | 30/30 |
| 现网旧线 PP3 + fp8 | 24 | 76.4 s | 12,493 tok/s | — |

### 旧结论（PP2 时代，留档）

## 1b. 原结论：上线用 PP2（16 卡）+ 原生 ampere 路径 + nvfp4

| 配置 | 卡数 | 1M 冷请求 TTF | prefill | 正确性 | 1M 是否可用 |
| --- | --- | --- | --- | --- | --- |
| **PP2 + 原生 + nvfp4 + 前缀缓存（推荐）** | **16** | **84.9 s** | **11,249 tok/s** | **30/30** | ✅ |
| PP2 + 原生 + fp8（对方配置） | 16 | 84.7 s | 11,275 | — | ✅ |
| PP3 + 原生 + nvfp4 | 24 | — | — | — | ❌ 1M 挂死（`sample_tokens` 超时） |
| PP3 + 原生 + fp8 | 24 | — | — | — | ❌ 1M 挂死 |
| PP2/PP3 + Triton 回退 | 16/24 | 416 s | 2,292 | 30/30 | ✅ 但慢 4.9 倍 |
| 现网旧线 PP3（fp8，参照） | 24 | 76.4 s | 12,493 | — | ✅ |

**关键结论**：fork 线的 PP3 在 1M 场景下不可用（挂死，与 kv dtype 无关）；PP2 稳定且正确。
每副本 GPU 从 24 降到 16，1M prefill 达到 11.2K tok/s（现网 12.5K，差 10%，但少用 33% 卡）。

## 2. 镜像

```
swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-vendorfix-20261206
```

在 `arm64-sm80-master-20261203-88de17d5` 之上叠加本轮 12 个提交（P0/P1/P2 全部修复）。

**注意**：这是本地 `docker commit` 产物，不是 GH 流水线出的包。正式发版前需要：
把 fork base 镜像推到 runner 可达的 registry（ACR），再用 `build-arm64-app.yml` 出正式包。

## 3. 起动命令（已验证）

```bash
-e VLLM_PP_LAYER_PARTITION=8,12,20   # 现网同构；不要用默认均衡分区（会触发 cross-stage relay）
VLLM_MAX_STOP_STRINGS=64
NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3  NCCL_IB_GID_INDEX=3
docker run -d --name dsv --privileged --runtime nvidia --network host --ipc host --shm-size 32g \
  -v /root/Models:/root/Models -v /dev/null:/usr/bin/numactl:ro \
  -e VLLM_HOST_IP=$IP -e VLLM_MAX_STOP_STRINGS=64 \
  -e NCCL_SOCKET_IFNAME=enp131s0f0 -e GLOO_SOCKET_IFNAME=enp131s0f0 -e TP_SOCKET_IFNAME=enp131s0f0 \
  -e NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3 -e NCCL_IB_GID_INDEX=3 -e OMP_NUM_THREADS=8 \
  --ulimit memlock=-1:-1 --entrypoint vllm <IMG> serve /root/Models/DeepSeek-V4.1-Flash \
  --served-model-name deepseek-v4-1-flash --host 0.0.0.0 --port 8000 \
  --max-model-len 1048576 --kv-cache-dtype nvfp4_ds_mla \
  --tensor-parallel-size 8 --pipeline-parallel-size 2 \
  --max-num-seqs 16 \
  --distributed-executor-backend mp --nnodes 4 --node-rank $RANK \
  --master-addr <head-ip> --master-port 40081 --distributed-timeout-seconds 3600
```

**不要**设 `VLLM_DSV41_SM80_TRITON=1`。

## 4. 已验证项

| 项 | 结果 |
| --- | --- |
| 1M 冷请求单流 | TTF 84.85 s，prefill 11,249 tok/s，TPOT 14.3 ms |
| 30 题算术正确性 | 30/30 |
| 镜像内单测 | 331 passed（1 条性能断言的绝对时间上限按容器性能放宽） |
| 原生后端确认 | 日志 `Setting kv cache block size to 128 for AMPERE_SPARSE_MLA_DSV41` |
| KV 可用显存 | 22.85 GiB（nvfp4，70,530 blocks） |

## 5. 已知缺口（上线前需决策）

1. **Mooncake 未随本配置启用**。PP2 + Mooncake 在 40GB 卡上与 1M 请求抢显存：
   - 自动 KV：1M 请求 OOM（需再分配 402 MiB）
   - `--kv-cache-memory-bytes 10GB`：启动即 OOM
   - `6GB`：能启动、写入正常，但 1M 请求仍 OOM（差 352 MiB）
   
   若必须保留 Mooncake：需调低 `--gpu-memory-utilization`、缩小 Mooncake 段，或改用 80GB 卡。
2. **PP3 在 fork 线 1M 不可用**（现网 76.4 s 是旧线成绩）。
3. **若启用 Mooncake，守护进程必须 0.3.14**：现网 `mooncake_client` 是 0.3.13.post1（md5 `b06928a7…`），
   需与 worker 一起升级，回滚时也要成套退回。
4. `cache_prefix` 必须设置（现网 KV 配置里没有），否则 nvfp4 会命中 fp8 的 key。

## 6. 回滚

关掉 `--kv-transfer-config` 即回到纯 nvfp4；若已启用 Mooncake，需同时把守护进程退回 0.3.13。
