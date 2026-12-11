#!/bin/bash
set -e
NAME=$1
ENV_SPEC=${2:-}
shift 2 2>/dev/null || shift $#
LOG=/root/ernie_perf/logs/${NAME}.log
mkdir -p /root/ernie_perf/logs
rm -f "$LOG"
ENVARGS=( -e NCCL_SOCKET_IFNAME=enp131s0f0 -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_TIMEOUT=22 -e NCCL_CROSS_NIC=0 )
if [[ ",$ENV_SPEC," != *",UNSET_NCCL_ALGO,"* ]]; then
  ENVARGS+=( -e NCCL_ALGO=Ring )
fi
if [ -n "$ENV_SPEC" ]; then
  IFS=',' read -ra KVS <<< "$ENV_SPEC"
  for kv in "${KVS[@]}"; do
    [ -n "$kv" ] && [ "$kv" != UNSET_NCCL_ALGO ] && ENVARGS+=( -e "$kv" )
  done
fi
docker exec ernie_slice pkill -9 -f vllm >/dev/null 2>&1 || true
sleep 2
CMD="vllm serve /root/Models/ERNIE-5.5-Slice8 --served-model-name slice8 --trust-remote-code --dtype bfloat16 --quantization experts_int8 --tensor-parallel-size 4 --pipeline-parallel-size 1 --distributed-executor-backend mp --max-model-len 262144 --block-size 256 --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7 --gpu-memory-utilization 0.85 --max-num-seqs 16 --host 10.0.0.218 --port 19880"
if [ $# -gt 0 ]; then
  for arg in "$@"; do CMD="$CMD $(printf '%q' "$arg")"; done
fi
docker exec -d "${ENVARGS[@]}" ernie_slice bash -c "$CMD > '$LOG' 2>&1"
echo "started $NAME"
