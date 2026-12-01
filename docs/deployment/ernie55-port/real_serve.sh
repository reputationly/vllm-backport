#!/bin/bash
# 2-node real-weight serve of the W4A16 artifact (TP4 x PP2 over ray v2).
cd /tmp || exit 1
LOG=/tmp/real.log
rm -f "$LOG"
MODEL=/models/Models/ERNIE-5.5-Flash-Base-W4A16
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC RAY_ADDRESS=10.0.0.134:6379 \
  VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 ERNIE_DEBUG_LOAD=1 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --max-model-len 8192 --block-size 256 --gpu-memory-utilization 0.60 --enforce-eager \
  --port 18160 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 90); do sleep 10; grep -q "Application startup complete" "$LOG" && break; grep -q "Engine core initialization failed" "$LOG" && break; done
echo "startup=$(grep -c 'Application startup complete' "$LOG")"
grep -m1 "KV cache size" "$LOG" | cut -c1-140
cat > /tmp/req8.json <<JSON
{"model":"$MODEL","prompt":"The capital of France is","max_tokens":16,"temperature":0}
JSON
curl -s -m 180 -X POST http://127.0.0.1:18160/v1/completions -H 'Content-Type: application/json' -d @/tmp/req8.json | head -c 400
echo
grep -m2 -E "ValueError|RuntimeError|not supported" "$LOG" | cut -c1-170
