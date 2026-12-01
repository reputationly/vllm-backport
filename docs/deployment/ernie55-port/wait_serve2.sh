#!/bin/bash
M=/w4a16/ERNIE-5.5-Flash-Base-W4A16
for _ in $(seq 1 480); do
  n=$(ls "$M" 2>/dev/null | grep -c safetensors)
  [ "$n" -ge 128 ] && [ -f "$M/model.safetensors.index.json" ] && break
  sleep 60
done
echo "=== artifact ready: $(ls $M 2>/dev/null | grep -c safetensors) shards $(date) ===" > /tmp/waiter2.log
du -sh "$M" >> /tmp/waiter2.log 2>&1
LOG=/tmp/real2.log
rm -f "$LOG"
cd /tmp || exit 1
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC RAY_ADDRESS=10.0.0.134:6379 \
  VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1 ERNIE_DEBUG_LOAD=1 \
  python3 -m vllm.entrypoints.openai.api_server \
  --model "$M" --distributed-executor-backend ray \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 \
  --max-model-len 8192 --block-size 256 --gpu-memory-utilization 0.60 --enforce-eager \
  --port 18170 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 90); do sleep 10; grep -q "Application startup complete" "$LOG" && break; grep -q "Engine core initialization failed" "$LOG" && break; done
echo "startup=$(grep -c 'Application startup complete' "$LOG")" >> /tmp/waiter2.log
grep -m1 "KV cache size" "$LOG" >> /tmp/waiter2.log 2>&1
cat > /tmp/req9.json <<JSON
{"model":"$M","prompt":"The capital of France is","max_tokens":16,"temperature":0}
JSON
curl -s -m 240 -X POST http://127.0.0.1:18170/v1/completions -H 'Content-Type: application/json' -d @/tmp/req9.json >> /tmp/waiter2.log 2>&1
echo >> /tmp/waiter2.log
python3 /tmp/golden_logprobs.py --base http://127.0.0.1:18170 --model "$M" --out /tmp/golden_w4a16.json >> /tmp/waiter2.log 2>&1
echo "=== done $(date) ===" >> /tmp/waiter2.log
