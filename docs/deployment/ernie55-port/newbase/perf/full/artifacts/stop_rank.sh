#!/bin/bash
docker exec ernie_full pkill -9 -f vllm >/dev/null 2>&1 || true
docker exec ernie_full pkill -9 -f 'VLLM::' >/dev/null 2>&1 || true
for i in $(seq 1 30); do
  if ! nvidia-smi --query-gpu=memory.used --format=csv,noheader | grep -qv '^4 MiB$'; then exit 0; fi
  sleep 2
done
exit 1
