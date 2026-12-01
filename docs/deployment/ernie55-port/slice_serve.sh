#!/bin/bash
# wait for slice12, then serve it single-node (TP4) on gpu50 and collect a completion
M=/w4a16/slice12
for _ in $(seq 1 180); do
  [ -f "$M/model.safetensors.index.json" ] && break
  sleep 30
done
LOG=/tmp/slice_serve.log
rm -f "$LOG"
echo "=== slicing done $(date) ===" > /tmp/slice_status.log
du -sh "$M" >> /tmp/slice_status.log 2>&1
cd /tmp || exit 1
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC ERNIE_DEBUG_LOAD=1 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model "$M" --tensor-parallel-size 4 \
  --max-model-len 2048 --block-size 256 --gpu-memory-utilization 0.55 --enforce-eager \
  --port 18190 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 60); do sleep 10; grep -q "Application startup complete" "$LOG" && break; grep -q "Engine initialization failed\|Engine core initialization failed" "$LOG" && break; done
echo "startup=$(grep -c 'Application startup complete' "$LOG")" >> /tmp/slice_status.log
grep -m1 "KV cache size" "$LOG" >> /tmp/slice_status.log 2>&1
cat > /tmp/reqs.json <<JSON
{"model":"$M","prompt":"The capital of France is","max_tokens":16,"temperature":0}
JSON
curl -s -m 180 -X POST http://127.0.0.1:18190/v1/completions -H 'Content-Type: application/json' -d @/tmp/reqs.json >> /tmp/slice_status.log 2>&1
echo >> /tmp/slice_status.log
grep -m2 -E "ValueError|RuntimeError" "$LOG" >> /tmp/slice_status.log 2>&1
echo "=== done $(date) ===" >> /tmp/slice_status.log
