#!/bin/bash
M=/w4a16/ERNIE-5.5-Flash-Base-W4A16
LOG=/tmp/full.log
rm -f "$LOG"
cd /tmp || exit 1
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC RAY_ADDRESS=10.0.0.134:6379 \
  VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 ERNIE_DEBUG_LOAD=1 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model "$M" --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --max-model-len 4096 --block-size 256 --gpu-memory-utilization 0.50 --enforce-eager \
  --port 18200 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 70); do sleep 10; grep -q "Application startup complete" "$LOG" && break; grep -q "Engine core initialization failed" "$LOG" && break; done
echo "startup=$(grep -c 'Application startup complete' "$LOG")"
grep -m1 "KV cache size" "$LOG" | cut -c1-140
cat > /tmp/rqf.json <<JSON
{"model":"$M","prompt":"The capital of France is","max_tokens":16,"temperature":0}
JSON
curl -s -m 240 -X POST http://127.0.0.1:18200/v1/completions -H 'Content-Type: application/json' -d @/tmp/rqf.json | head -c 400
echo
grep -m2 -E "ValueError|RuntimeError|No such file" "$LOG" | cut -c1-170
