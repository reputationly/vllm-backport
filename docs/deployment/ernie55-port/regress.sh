#!/bin/bash
# BF16 baseline regression: the unquantized path must always start and answer.
# usage: bash regress.sh [port]
PORT=${1:-18530}
MODEL=${MODEL:-/w4a16/bf16_4}
LOG=/tmp/regress.log
RES=/tmp/regress_result.txt
rm -f "$LOG" "$RES"
pkill -9 -f openai.api_server >/dev/null 2>&1
pkill -9 -f "VLLM::Worker" >/dev/null 2>&1
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
sleep 4
setsid nohup env VLLM_KV_CACHE_LAYOUT=BLNHC \
  python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --tensor-parallel-size 4 \
  --max-model-len 1024 --block-size 256 --gpu-memory-utilization 0.60 --enforce-eager \
  --port "$PORT" --host 0.0.0.0 > "$LOG" 2>&1 &
for _ in $(seq 1 45); do
  sleep 10
  grep -q "Application startup complete" "$LOG" && break
  grep -q "initialization failed" "$LOG" && break
done
startup=$(grep -c "Application startup complete" "$LOG")
kv=$(grep -m1 -o "GPU KV cache size: [0-9,]*" "$LOG")
printf '{"model":"%s","prompt":"The capital of France is","max_tokens":8,"temperature":0}\n' "$MODEL" > /tmp/rq.json
body=$(curl -s -m 60 -X POST "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' -d @/tmp/rq.json)
n_choices=$(printf '%s' "$body" | grep -c '"choices"')
err=$(grep -m1 -E "KeyError|ValueError|RuntimeError|size of tensor" "$LOG" | cut -c1-160)
{
  echo "startup=$startup"
  echo "kv=$kv"
  echo "completion_ok=$n_choices"
  [ -n "$err" ] && echo "error=$err"
  if [ "$startup" = "1" ] && [ "$n_choices" = "1" ]; then
    echo "RESULT=PASS"
  else
    echo "RESULT=FAIL"
  fi
} > "$RES"
cat "$RES"
