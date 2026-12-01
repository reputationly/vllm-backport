#!/bin/bash
cd /tmp || exit 1
python3 /tmp/bench2.py --base http://127.0.0.1:18930 \
  --contexts 128 512 1024 --concurrencies 1 8 32 --max-tokens 64 > /tmp/sweep.txt 2>&1
echo "=== done ===" >> /tmp/sweep.txt
