#!/bin/bash
M=/w4a16/full43v2
LOG=/tmp/v2.log
rm -f "$LOG"
pkill -9 -f openai.api_server >/dev/null 2>&1
pkill -9 -f "VLLM::Worker" >/dev/null 2>&1
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
sleep 4
cd /tmp || exit 1
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC RAY_ADDRESS=10.0.0.134:6379 \
  VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model "$M" --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --max-model-len 8192 --block-size 256 --gpu-memory-utilization 0.75 --enforce-eager \
  --port 18600 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 90); do
  sleep 10
  grep -q "Application startup complete" "$LOG" && break
  grep -q "Engine core initialization failed" "$LOG" && break
done
{
  echo "startup=$(grep -c 'Application startup complete' "$LOG")"
  grep -m1 "KV cache size" "$LOG"
  grep -m1 -E "KeyError|ValueError|RuntimeError|OutOfMemory|size of tensor" "$LOG" | cut -c1-180
} > /tmp/v2_status.txt 2>&1
