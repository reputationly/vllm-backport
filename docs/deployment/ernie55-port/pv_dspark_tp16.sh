#!/bin/bash
LOG=/tmp/pv_dspark_tp16.log
rm -f "$LOG"
pkill -9 -f openai.api_server >/dev/null 2>&1
sleep 4
cd /tmp || exit 1
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC RAY_ADDRESS=10.0.0.11:6530 \
  VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model /models/Models/ERNIE-5.5-Flash-Preview-BF16 \
  --served-model-name ernie55-preview \
  --trust-remote-code --quantization experts_int8 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}' \
  --reasoning-parser ernie5 --tool-call-parser ernie5 \
  --distributed-executor-backend ray \
  --tensor-parallel-size 16 --pipeline-parallel-size 1 \
  --max-model-len 1048576 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --block-size 256 --kv-cache-dtype fp8 \
  --long-prefill-token-threshold 8192 \
  --gpu-memory-utilization 0.90 \
  --port 19210 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 180); do
  sleep 10
  grep -q "Application startup complete" "$LOG" && break
  grep -q "Engine core initialization failed" "$LOG" && break
done
{
  echo "startup=$(grep -c 'Application startup complete' "$LOG")"
  grep -m1 "KV cache size" "$LOG"
  grep -m1 -iE "MoE backend|kv cache dtype" "$LOG"
  grep -m1 -E "OutOfMemory|No available memory|ValueError|RuntimeError" "$LOG" | cut -c1-190
} > /tmp/pv_dspark_tp16_status.txt 2>&1
