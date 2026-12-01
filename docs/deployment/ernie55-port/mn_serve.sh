#!/bin/bash
cd /tmp || exit 1
LOG=/tmp/mn7.log
rm -f "$LOG"
MODEL=/models/Models/ERNIE-5.5-Flash-Base-BF16
OVR="$(cat /tmp/tiny_mixed.json)"
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC RAY_ADDRESS=10.0.0.134:6379 \
  VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --load-format dummy --hf-overrides "$OVR" \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --distributed-executor-backend ray \
  --max-model-len 8192 --block-size 256 --gpu-memory-utilization 0.60 --enforce-eager \
  --port 18156 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 60); do sleep 5; grep -q "Application startup complete" "$LOG" && break; done
echo "startup=$(grep -c 'Application startup complete' "$LOG")"
grep -m1 "KV cache size" "$LOG" | cut -c1-130
cat > /tmp/req7.json <<JSON
{"model":"$MODEL","prompt":"Hello world","max_tokens":8,"temperature":0}
JSON
curl -s -m 120 -X POST http://127.0.0.1:18156/v1/completions -H 'Content-Type: application/json' -d @/tmp/req7.json | head -c 240
echo
grep -m2 -E "ValueError|RuntimeError" "$LOG" | cut -c1-170
