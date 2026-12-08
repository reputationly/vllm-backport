#!/bin/bash
# BF16 基线：5 节点 20 卡，TP4 x PP5，端口 19700
LOG=/tmp/int8.log
rm -f "$LOG"
HEAD_IP=${HEAD_IP:?}
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
  VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 RAY_ADDRESS=${HEAD_IP}:6800 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model /models/Models/ERNIE-5.5-Flash-Preview-BF16 --quantization experts_int8 \
  --served-model-name ernie-int8 \
  --trust-remote-code --reasoning-parser ernie5 --tool-call-parser ernie5 \
  --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 5 \
  --max-model-len 65536 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --block-size 256 --kv-cache-dtype fp8 --long-prefill-token-threshold 8192 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":32}' \
  --gpu-memory-utilization 0.90 \
  --port 19710 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 240); do
  sleep 10
  grep -q "Application startup complete" "$LOG" && break
  grep -q "Engine core initialization failed" "$LOG" && break
done
{
  echo "startup=$(grep -c 'Application startup complete' "$LOG")"
  grep -m1 "KV cache size" "$LOG"
  grep -m1 -iE "Error|ValueError|OutOfMemory" "$LOG" | cut -c1-180
} > /tmp/int8_status.txt 2>&1
