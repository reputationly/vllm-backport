#!/bin/bash
cd /tmp || exit 1
python3 /tmp/bench3.py --base http://127.0.0.1:18970 --contexts 128 --concurrencies 8 64 --max-tokens 64 > /tmp/sweep5.txt 2>&1
python3 /tmp/bench3.py --base http://127.0.0.1:18970 --contexts 512 1024 --concurrencies 32 --max-tokens 64 >> /tmp/sweep5.txt 2>&1
echo "=== done ===" >> /tmp/sweep5.txt
