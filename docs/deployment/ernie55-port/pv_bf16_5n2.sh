#!/bin/bash
LOG=/tmp/pv_bf16_5n4.log
rm -f "$LOG"
pkill -9 -f openai.api_server >/dev/null 2>&1
sleep 4
cd /tmp || exit 1
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC RAY_ADDRESS=10.0.0.11:6484 \
  VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model /models/Models/ERNIE-5.5-Flash-Preview-BF16 \
  --served-model-name ernie55-preview \
  --trust-remote-code \
  --reasoning-parser ernie5 \
  --tool-call-parser ernie5 \
  --enable-auto-tool-choice \
  --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 5 \
  --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 8 \
  --block-size 256 --gpu-memory-utilization 0.93 --enforce-eager \
  --port 19170 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 180); do
  sleep 10
  grep -q "Application startup complete" "$LOG" && break
  grep -q "Engine core initialization failed" "$LOG" && break
done
{
  echo "startup=$(grep -c 'Application startup complete' "$LOG")"
  grep -m1 "KV cache size" "$LOG"
  grep -m1 -iE "MoE backend|Selected .*Kernel" "$LOG"
  grep -m1 -E "OutOfMemory|No available memory|ValueError|RuntimeError" "$LOG" | cut -c1-190
} > /tmp/pv_bf16_5n4_status.txt 2>&1
