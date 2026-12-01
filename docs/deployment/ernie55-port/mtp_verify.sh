#!/bin/bash
cd /tmp || exit 1
LOG=/tmp/mtpv.log
OVR="$(cat /tmp/mtp12.json)"
MODEL="${MODEL:-/root/Models/ERNIE-5.5-Flash-Base-BF16}"
rm -f "$LOG"
setsid nohup env PYTHONPATH=/opt/ernie_compat VLLM_KV_CACHE_LAYOUT=BLNHC \
  python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --load-format dummy --hf-overrides "$OVR" \
  --max-model-len 4096 --block-size 256 --gpu-memory-utilization 0.60 --enforce-eager \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --port 18110 --host 127.0.0.1 > "$LOG" 2>&1 &
for _ in $(seq 1 60); do sleep 5; grep -q "Application startup complete" "$LOG" && break; done
echo "startup=$(grep -c 'Application startup complete' "$LOG")"
grep -m1 "KV cache size" "$LOG" | cut -c1-120
grep -m1 -iE "speculative|mtp" "$LOG" | cut -c1-140
cat > /tmp/req4.json <<JSON
{"model":"$MODEL","prompt":"Hello world, this is a speculative decoding test","max_tokens":32,"temperature":0}
JSON
curl -s -m 90 -X POST http://127.0.0.1:18110/v1/completions -H 'Content-Type: application/json' -d @/tmp/req4.json | head -c 260
echo
echo "--- spec metrics ---"
curl -s -m 15 http://127.0.0.1:18110/metrics | grep -iE "spec_decode" | head -6
