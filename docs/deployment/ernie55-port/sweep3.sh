#!/bin/bash
cd /tmp || exit 1
python3 /tmp/bench2.py --base http://127.0.0.1:18950 --contexts 128 --concurrencies 64 128 --max-tokens 64 > /tmp/sweep3.txt 2>&1
python3 /tmp/bench2.py --base http://127.0.0.1:18950 --contexts 1024 --concurrencies 32 --max-tokens 64 >> /tmp/sweep3.txt 2>&1
python3 /tmp/bench2.py --base http://127.0.0.1:18950 --contexts 2048 --concurrencies 16 --max-tokens 64 >> /tmp/sweep3.txt 2>&1
echo "=== done ===" >> /tmp/sweep3.txt
