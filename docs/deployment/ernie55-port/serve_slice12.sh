#!/bin/bash
M=/w4a16/slice12
LOG=/tmp/s12.log
rm -f "$LOG"
cd /tmp || exit 1
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC ERNIE_DEBUG_LOAD=1 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model "$M" --tensor-parallel-size 4 \
  --max-model-len 2048 --block-size 256 --gpu-memory-utilization 0.55 --enforce-eager \
  --port 18190 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 60); do sleep 10; grep -q "Application startup complete" "$LOG" && break; grep -q "Engine core initialization failed\|Engine initialization failed" "$LOG" && break; done
echo "startup=$(grep -c 'Application startup complete' "$LOG")"
grep -m1 "KV cache size" "$LOG" | cut -c1-140
cat > /tmp/rq.json <<JSON
{"model":"$M","prompt":"The capital of France is","max_tokens":16,"temperature":0}
JSON
curl -s -m 180 -X POST http://127.0.0.1:18190/v1/completions -H 'Content-Type: application/json' -d @/tmp/rq.json | head -c 400
echo
grep -m2 -E "ValueError|RuntimeError|not supported|Marlin|WNA16" "$LOG" | cut -c1-160
