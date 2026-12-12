#!/bin/bash
set -e
IMG=crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-backport:arm64-sm80-ernie55-rc5base-20261211-d383c873
mkdir -p /root/ernie_v2/jitcache
docker rm -f ernie_v2 >/dev/null 2>&1 || true
docker run -d --name ernie_v2 --gpus all --network host --ipc host --shm-size=64g \
  -v /root/Models:/root/Models \
  -v /root/ernie_v2:/root/ernie_v2 \
  -v /root/ernie_v2/jitcache:/root/.cache \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 -e VLLM_REASONING_OUTPUT_AS_REASONING_CONTENT=1 \
  -e NCCL_SOCKET_IFNAME=enp131s0f0 -e GLOO_SOCKET_IFNAME=enp131s0f0 -e TP_SOCKET_IFNAME=enp131s0f0 \
  -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_TIMEOUT=22 -e NCCL_CROSS_NIC=0 -e NCCL_ALGO=Ring \
  --entrypoint /bin/bash "$IMG" -c 'sleep infinity' >/dev/null
echo setup_ok
