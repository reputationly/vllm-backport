#!/bin/bash
RANK=$1; MASTER=10.0.0.229; IP=$(hostname -I | awk '{print $1}'); PORT=$((19870 + RANK))
T=swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-ernie55-newbase-20261209-487635cc1c
docker rm -f ernie_pp4 >/dev/null 2>&1
EXTRA=""; [ "$RANK" != "0" ] && EXTRA="--headless"
docker run -d --name ernie_pp4 --gpus all --network host --ipc host --shm-size=64g \
  -v /root/Models:/root/Models -e VLLM_HOST_IP=$IP \
  -e NCCL_SOCKET_IFNAME=enp131s0f0 -e GLOO_SOCKET_IFNAME=enp131s0f0 -e TP_SOCKET_IFNAME=enp131s0f0 \
  -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_TIMEOUT=22 -e NCCL_CROSS_NIC=0 -e NCCL_ALGO=Ring \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 -e VLLM_REASONING_OUTPUT_AS_REASONING_CONTENT=1 \
  --entrypoint vllm $T serve /root/Models/ERNIE-5.5-Flash-Preview-BF16 \
  --served-model-name ernie55 --trust-remote-code --dtype=bfloat16 \
  --quantization=experts_int8 --tensor-parallel-size=4 --pipeline-parallel-size=4 \
  --distributed-executor-backend=mp --nnodes 4 --node-rank $RANK \
  --master-addr $MASTER --master-port 40500 $EXTRA \
  --max-model-len=-1 --block-size=256 --kv-cache-dtype=fp8 \
  --kv-cache-dtype-skip-layers 7 14 21 28 35 42 --gpu-memory-utilization=0.85 --max-num-seqs=16 \
  --distributed-timeout-seconds=3600 --cpu-distributed-timeout-seconds=3600 \
  --reasoning-parser=ernie5 --tool-call-parser=ernie5 --enable-auto-tool-choice \
  --host $IP --port $PORT >/dev/null
echo "rank $RANK $IP:$PORT"
