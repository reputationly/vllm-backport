#!/bin/bash
# WP1 forward smoke test. Usage: CFG=/tmp/tiny_hca2.json PORT=18020 bash /tmp/wp1_gen.sh
CFG="${CFG:-/tmp/tiny_mixed.json}"
PORT="${PORT:-18016}"
LOG="${LOG:-/tmp/gen2.log}"
cd /tmp || exit 1
rm -f "$LOG"
python3 -m vllm.entrypoints.openai.api_server \
  --model /root/Models/ERNIE-5.5-Flash-Base-BF16 \
  --load-format dummy --hf-overrides "$(cat "$CFG")" \
  --tensor-parallel-size 1 --max-model-len 2048 --block-size 256 \
  --gpu-memory-utilization 0.5 --enforce-eager \
  --port "$PORT" --host 127.0.0.1 > "$LOG" 2>&1 &
SRV=$!
for _ in $(seq 1 40); do
  sleep 5
  if grep -q "Application startup complete" "$LOG"; then break; fi
done
echo "startup_marker=$(grep -c 'Application startup complete' "$LOG")"
grep -m1 "GPU KV cache size" "$LOG" | cut -c1-140
curl -s -m 90 "http://127.0.0.1:${PORT}/v1/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"/root/Models/ERNIE-5.5-Flash-Base-BF16\",\"prompt\":\"Hello world\",\"max_tokens\":8,\"temperature\":0}" \
  | head -c 400
echo
grep -m1 -E "device-side assert|RuntimeError|AssertionError" "$LOG" | cut -c1-140
kill "$SRV" 2>/dev/null
wait "$SRV" 2>/dev/null
echo done
