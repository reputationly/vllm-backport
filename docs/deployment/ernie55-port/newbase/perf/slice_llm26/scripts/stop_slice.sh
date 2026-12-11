#!/bin/bash
docker exec ernie_slice pkill -9 -f vllm >/dev/null 2>&1 || true
docker exec ernie_slice pkill -9 -f 'VLLM::' >/dev/null 2>&1 || true
for i in $(seq 1 20); do
  if ! nvidia-smi --query-gpu=memory.used --format=csv,noheader | grep -qv '^4 MiB$'; then
    break
  fi
  sleep 2
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
