#!/bin/bash
pkill -9 -f openai.api_server; sleep 3
LOG=/tmp/vb.log
rm -f "$LOG"
cd /tmp || exit 1
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC \
  python3 -m vllm.entrypoints.openai.api_server \
  --model /w4a16/bf16_4 --tensor-parallel-size 4 \
  --max-model-len 1024 --block-size 256 --gpu-memory-utilization 0.60 --enforce-eager \
  --port 18520 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 50); do
  sleep 10
  grep -q "Application startup complete" "$LOG" && break
  grep -q "initialization failed" "$LOG" && break
done
{
  echo "startup=$(grep -c 'Application startup complete' "$LOG")"
  grep -m1 "KV cache size" "$LOG"
  grep -m1 -E "KeyError|ValueError|RuntimeError|size of tensor" "$LOG"
  cat > /tmp/q.json <<JSON
{"model":"/w4a16/bf16_4","prompt":"The capital of France is","max_tokens":8,"temperature":0}
JSON
  curl -s -m 60 -X POST http://127.0.0.1:18520/v1/completions -H 'Content-Type: application/json' -d @/tmp/q.json | head -c 200
  echo
} > /tmp/vb_result.txt 2>&1
