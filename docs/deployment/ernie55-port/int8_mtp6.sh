#!/bin/bash
LOG=/tmp/int8_mtp6.log
rm -f "$LOG"
pkill -9 -f openai.api_server >/dev/null 2>&1
pkill -9 -f "VLLM::Worker" >/dev/null 2>&1
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
sleep 5
cd /tmp || exit 1
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC RAY_ADDRESS=10.0.0.134:6379 \
  VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model /models/Models/ERNIE-5.5-Flash-Base-BF16 --tokenizer /w4a16/tok_fixed \
  --quantization experts_int8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
  --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 4 \
  --max-model-len 512 --block-size 256 --gpu-memory-utilization 0.82 \
  --port 18995 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 240); do
  sleep 15
  grep -q "Application startup complete" "$LOG" && break
  grep -q "Engine core initialization failed" "$LOG" && break
done
{
  echo "startup=$(grep -c 'Application startup complete' "$LOG")"
  grep -m1 "KV cache size" "$LOG"
  grep -m2 -iE "speculat|draft" "$LOG" | cut -c1-150
  grep -m1 -E "OutOfMemory|No available memory|ValueError|RuntimeError" "$LOG" | cut -c1-170
} > /tmp/int8_mtp6_status.txt 2>&1
