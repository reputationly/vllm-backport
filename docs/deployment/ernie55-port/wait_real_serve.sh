#!/bin/bash
# wait for the NFS copy, then serve real W4A16 weights across 2 nodes and collect golden logprobs
M=/models/Models/ERNIE-5.5-Flash-Base-W4A16
for _ in $(seq 1 240); do
  n=$(ls "$M" 2>/dev/null | grep -c safetensors)
  [ "$n" -ge 128 ] && [ -f "$M/model.safetensors.index.json" ] && break
  sleep 30
done
echo "=== artifact ready: $(ls $M 2>/dev/null | grep -c safetensors) shards at $(date) ===" > /tmp/waiter.log
du -sh "$M" >> /tmp/waiter.log 2>&1
bash /tmp/real_serve.sh >> /tmp/waiter.log 2>&1
python3 /tmp/golden_logprobs.py --base http://127.0.0.1:18160 --model "$M" --out /tmp/golden_w4a16.json >> /tmp/waiter.log 2>&1
echo "=== done $(date) ===" >> /tmp/waiter.log
