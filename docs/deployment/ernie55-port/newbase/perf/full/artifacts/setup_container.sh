#!/bin/bash
set -e
IMG=swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-ernie55-newbase-20261209-487635cc1c
mkdir -p /root/ernie_full/jitcache
docker rm -f ernie_full >/dev/null 2>&1 || true
docker run -d --name ernie_full --gpus all --network host --ipc host --shm-size=64g \
  -v /root/Models:/root/Models \
  -v /root/ernie_full:/root/ernie_full \
  -v /root/ernie_full/rc5_native.py:/usr/local/lib/python3.12/dist-packages/vllm_ernie/rc5_native.py:ro \
  -v /root/ernie_full/jitcache:/root/.cache \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 -e VLLM_REASONING_OUTPUT_AS_REASONING_CONTENT=1 \
  -e NCCL_SOCKET_IFNAME=enp131s0f0 -e GLOO_SOCKET_IFNAME=enp131s0f0 -e TP_SOCKET_IFNAME=enp131s0f0 \
  -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_TIMEOUT=22 -e NCCL_CROSS_NIC=0 -e NCCL_ALGO=Ring \
  --entrypoint /bin/bash "$IMG" -c 'sleep infinity' >/dev/null
echo setup_ok
