#!/bin/bash
LOG=/tmp/int8_long2.log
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
  --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 3 \
  --max-model-len 1048576 --block-size 256 --gpu-memory-utilization 0.85 --max-num-batched-tokens 4096 --max-num-seqs 2 \
  --port 19010 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 240); do
  sleep 15
  grep -q "Application startup complete" "$LOG" && break
  grep -q "Engine core initialization failed" "$LOG" && break
done
{
  echo "startup=$(grep -c 'Application startup complete' "$LOG")"
  grep -m1 "KV cache size" "$LOG"
  grep -m2 -iE "max seq len|max_num_batched|chunked prefill" "$LOG"
  grep -m1 -E "OutOfMemory|No available memory|ValueError|RuntimeError" "$LOG" | cut -c1-170
} > /tmp/int8_long2_status.txt 2>&1
