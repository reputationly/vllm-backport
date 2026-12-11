#!/bin/bash
set -e
RANK=$1; SERVER=$2; ENV_SPEC=${3:-}
shift 3 2>/dev/null || shift $#
IP=$(ip -4 addr show enp131s0f0 | awk '/inet/{print $2}' | cut -d/ -f1)
PORT=$((19880 + RANK))
MASTER=10.0.0.195
MASTER_PORT=40520
LOG=/root/ernie_full/${SERVER}_rank${RANK}.log
rm -f "$LOG"
ENVARGS=( -e VLLM_HOST_IP=$IP )
if [ -n "$ENV_SPEC" ]; then
  IFS=';' read -ra KVS <<< "$ENV_SPEC"
  for kv in "${KVS[@]}"; do [ -n "$kv" ] && ENVARGS+=( -e "$kv" ); done
fi
docker exec ernie_full pkill -9 -f vllm >/dev/null 2>&1 || true
docker exec ernie_full pkill -9 -f 'VLLM::' >/dev/null 2>&1 || true
sleep 2
EXTRA=""
[ "$RANK" != "0" ] && EXTRA="--headless"
CMD="vllm serve /root/Models/ERNIE-5.5-Flash-Preview-BF16 --served-model-name ernie55 --trust-remote-code --dtype=bfloat16 --quantization=experts_int8 --tensor-parallel-size=4 --pipeline-parallel-size=5 --distributed-executor-backend=mp --nnodes 5 --node-rank $RANK --master-addr $MASTER --master-port $MASTER_PORT $EXTRA --max-model-len 1048576 --block-size=256 --kv-cache-dtype=fp8 --kv-cache-dtype-skip-layers 7 14 21 28 35 42 --gpu-memory-utilization=0.85 --max-num-seqs=16 --distributed-timeout-seconds=3600 --cpu-distributed-timeout-seconds=3600 --reasoning-parser=ernie5 --tool-call-parser=ernie5 --enable-auto-tool-choice --host $IP --port $PORT"
for arg in "$@"; do CMD="$CMD $(printf '%q' "$arg")"; done
docker exec -d "${ENVARGS[@]}" ernie_full bash -c "$CMD > '$LOG' 2>&1"
echo started_rank${RANK}
