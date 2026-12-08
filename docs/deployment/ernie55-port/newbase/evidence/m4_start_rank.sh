#!/bin/bash
RANK="${1:?}"; IP=$(hostname -I | awk '{print $1}'); PORT=$((19860 + RANK))
EXTRA=""; [ "$RANK" != "0" ] && EXTRA="--headless"
docker exec m4 pkill -9 -f vllm >/dev/null 2>&1; sleep 2
docker exec -d m4 bash -c "vllm serve /root/Models/ERNIE-5.5-Flash-Preview-BF16 \
  --served-model-name ernie55 --trust-remote-code --dtype bfloat16 \
  --quantization experts_int8 \
  --distributed-executor-backend mp --nnodes 5 --node-rank $RANK \
  --master-addr 10.0.0.229 --master-port 40400 $EXTRA \
  --tensor-parallel-size 4 --pipeline-parallel-size 5 \
  --max-model-len 65536 --block-size 256 \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7 14 21 28 35 42 \
  --gpu-memory-utilization 0.85 --host $IP --port $PORT > /tmp/serve.log 2>&1"
echo "rank $RANK started ($IP:$PORT)"
