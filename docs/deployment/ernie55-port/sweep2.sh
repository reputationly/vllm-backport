#!/bin/bash
cd /tmp || exit 1
python3 /tmp/bench2.py --base http://127.0.0.1:18940 \
  --contexts 128 --concurrencies 64 128 --max-tokens 64 > /tmp/sweep2.txt 2>&1
python3 /tmp/bench2.py --base http://127.0.0.1:18940 \
  --contexts 512 --concurrencies 32 64 --max-tokens 64 >> /tmp/sweep2.txt 2>&1
python3 /tmp/bench2.py --base http://127.0.0.1:18940 \
  --contexts 1024 --concurrencies 8 32 --max-tokens 64 >> /tmp/sweep2.txt 2>&1
echo "=== done ===" >> /tmp/sweep2.txt
