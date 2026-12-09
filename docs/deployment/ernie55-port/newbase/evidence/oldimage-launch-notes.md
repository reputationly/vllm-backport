# 老镜像（交付 INT8）启动踩坑记录（2026-12-09）

目标是让老镜像在同样 4 台上跑起来，做质量与 E8 的 A/B。镜像已分发到位
（`docker save | zstd` → 11.2 GB 落 NFS，四台 `docker load` 成功）。

## 坑 1：必须带 `FULL_DECODE_ONLY` 的 cudagraph 配置

```
RuntimeError: Ernie5_5ForCausalLM: piecewise CUDA graphs
(cudagraph_mode=FULL_AND_PIECEWISE) unavailable, model is not torch.compile-able
```

老镜像用的是交付文档里的 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY",
"max_cudagraph_capture_size":32}'`（配合 `VLLM_KV_CACHE_LAYOUT=BLNHC`、
`VLLM_USE_BREAKABLE_CUDAGRAPH=0`）。不带就起不来。

## 坑 2：`docker cp` 到一个已存在的符号链接会静默写穿

我用 `docker cp /dev/stdin mold:/tmp/serve_old.sh <<EOF` 写启动脚本，容器里得到的是
`/tmp/serve_old.sh -> /proc/self/fd/0` 的**悬空符号链接**；之后再用 `docker cp` 覆盖同一路径
也不会替换链接，导致"脚本存在但执行无效、`serve.log` 根本没生成"，白等两轮。
正确做法：换文件名（`serve2.sh`）或先 `rm -f`。

## 坑 3：跨节点 mp 在这套老镜像上不通（gloo 失败）

```
Worker_PP0_TP0 ... gloo/transport/tcp ... RuntimeError (connection failed)
```
四台的本地 16 个 rank 都起来了（`world_size=16`），失败在**跨节点 gloo 建链**。
交付文档写的就是 `--distributed-executor-backend ray` + `VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1`
（v1 执行器跨节点不通）。所以老镜像这一侧**必须走 ray**，不能照搬新基座的 mp 方式。

## 下一轮做法（照交付文档）

```bash
# head
docker exec <head> bash -c 'ray start --head --port=6720 --num-gpus 4'
# workers
docker exec <w> bash -c 'ray start --address=<head_ip>:6720 --num-gpus 4 --node-ip-address=<w_ip>'
# serve（注意 max-model-len 与 KV 预算按 64K 档对齐，便于与新基座同口径）
RAY_ADDRESS=<head_ip>:6720 VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 \
VLLM_KV_CACHE_LAYOUT=BLNHC VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
vllm serve ... --distributed-executor-backend ray --tensor-parallel-size 4 --pipeline-parallel-size 4 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":32}'
```

## 新基座侧已完成的对照准备

- 同一份 `quality_suite.py`（needle / 长文 PPL / 51 题），
  修了 filler 的 token 估算（每段≈35 token）并给 needle 加了**唯一前缀 nonce**（绕开前缀缓存）；
- 新基座 64K 配置下：PPL **1.0127**、QA **48/51**、needle **4/9**（8K 三档全过、32K 一档过、60K 全未过）。
