#!/bin/bash
LOG=/tmp/slice8_serve.log
rm -f "$LOG"
setsid nohup env VLLM_USE_BREAKABLE_CUDAGRAPH=0 VLLM_HOST_IP=10.0.0.229 \
  vllm serve /root/Models/ERNIE-5.5-Slice8 \
  --served-model-name slice8 \
  --trust-remote-code --dtype bfloat16 \
  --tensor-parallel-size 4 --pipeline-parallel-size 1 \
  --distributed-executor-backend mp \
  --max-model-len 4096 --block-size 256 \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7 \
  --kernel-config '{"enable_jit_warmup": false}' \
  --gpu-memory-utilization 0.85 \
  --port 19800 > "$LOG" 2>&1 &
for _ in $(seq 1 90); do
  sleep 10
  grep -q "Application startup complete" "$LOG" && break
  grep -qE "Engine core initialization failed|Traceback" "$LOG" && break
done
{
  echo "startup=$(grep -c 'Application startup complete' "$LOG")"
  grep -m1 "KV cache size" "$LOG"
  grep -m2 -E "\[ernie-compat\]|\[ernie-dsa\]" "$LOG"
  grep -m1 -E "RuntimeError|ValueError|Error:|AssertionError" "$LOG" | cut -c1-200
} > /tmp/slice8_status.txt 2>&1
