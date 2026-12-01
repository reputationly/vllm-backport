#!/bin/bash
set -euo pipefail
NAME=vllm-backport-worker46
IMG=crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-backport:arm64-sm80-20261021-1441-b5558c8f
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus all --network host --ipc host --shm-size=32g \
  --device /dev/infiniband --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /root/Models:/models/Models:ro -v /root/ernie_out:/w4a16 \
  -e NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3 -e NCCL_IB_GID_INDEX=3 \
  -e NCCL_SOCKET_IFNAME=enp131s0f0 -e GLOO_SOCKET_IFNAME=enp131s0f0 \
  -e VLLM_HOST_IP=10.0.0.168 -e NCCL_ALGO=Ring -e NCCL_PROTO=Simple \
  --entrypoint /bin/bash "$IMG" -c 'sleep infinity' >/dev/null
echo "created $NAME"
ls /root/ernie_out/ERNIE-5.5-Flash-Base-W4A16 | grep -c safetensors
