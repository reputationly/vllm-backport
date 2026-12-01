#!/bin/bash
M=${M:-/models/Models/ERNIE-5.5-Flash-Base-FP8}
LOG=${LOG:-/tmp/fp8.log}
PORT=${PORT:-18500}
rm -f "$LOG"
cd /tmp || exit 1
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC RAY_ADDRESS=10.0.0.134:6379 \
  VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model "$M" --tokenizer /w4a16/tok_fixed --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --max-model-len 2048 --block-size 256 --gpu-memory-utilization 0.88 --enforce-eager \
  --max-num-batched-tokens 512 \
  --port "$PORT" --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 80); do sleep 10; grep -q "Application startup complete" "$LOG" && break; grep -q "Engine core initialization failed" "$LOG" && break; done
echo "startup=$(grep -c 'Application startup complete' "$LOG")"
grep -m1 "KV cache size" "$LOG" | cut -c1-120
grep -m2 -E "ValueError|RuntimeError|OutOfMemory" "$LOG" | cut -c1-160
