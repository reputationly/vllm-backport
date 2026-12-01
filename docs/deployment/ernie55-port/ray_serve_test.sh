#!/bin/bash
cd /tmp || exit 1
LOG=/tmp/ray.log
rm -f "$LOG"
MODEL=/models/Models/ERNIE-5.5-Flash-Base-BF16
OVR="$(cat /tmp/tiny_mixed.json)"
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC RAY_ADDRESS=10.0.0.216:6379 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --load-format dummy --hf-overrides "$OVR" \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --distributed-executor-backend ray \
  --max-model-len 8192 --block-size 256 --gpu-memory-utilization 0.60 --enforce-eager \
  --port 18141 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 48); do sleep 5; grep -q "Application startup complete" "$LOG" && break; done
echo "startup=$(grep -c 'Application startup complete' "$LOG")"
grep -m1 "KV cache size" "$LOG" | cut -c1-130
cat > /tmp/req6.json <<JSON
{"model":"$MODEL","prompt":"Hello world","max_tokens":8,"temperature":0}
JSON
curl -s -m 90 -X POST http://127.0.0.1:18141/v1/completions -H 'Content-Type: application/json' -d @/tmp/req6.json | head -c 240
echo
grep -m2 -E "ActorHandleNotFound|RuntimeError|ValueError" "$LOG" | cut -c1-150
