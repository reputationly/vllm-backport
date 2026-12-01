#!/bin/bash
LOG=/tmp/qcheck.log
rm -f "$LOG"
pkill -9 -f openai.api_server >/dev/null 2>&1
pkill -9 -f "VLLM::Worker" >/dev/null 2>&1
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
sleep 4
cd /tmp || exit 1
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC \
  python3 -m vllm.entrypoints.openai.api_server \
  --model /w4a16/r6 --tensor-parallel-size 1 \
  --max-model-len 1024 --block-size 256 --gpu-memory-utilization 0.50 --enforce-eager \
  --port 18540 --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 40); do
  sleep 10
  grep -q "Application startup complete" "$LOG" && break
  grep -q "initialization failed" "$LOG" && break
done
{
  echo "startup=$(grep -c 'Application startup complete' "$LOG")"
  grep -m1 -E "KeyError|ValueError|RuntimeError|size of tensor|were not initialized" "$LOG" | cut -c1-200
} > /tmp/qcheck_result.txt 2>&1
