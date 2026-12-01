#!/bin/bash
cd /tmp || exit 1
python3 /tmp/bench_1m.py --base http://127.0.0.1:19010 \
  --model /models/Models/ERNIE-5.5-Flash-Base-BF16 \
  --target-tokens 1000000 --max-tokens 32 > /tmp/result_1m.txt 2>&1
echo "=== done ===" >> /tmp/result_1m.txt
