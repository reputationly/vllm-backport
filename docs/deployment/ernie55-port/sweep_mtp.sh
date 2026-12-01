#!/bin/bash
cd /tmp || exit 1
python3 /tmp/bench3.py --base http://127.0.0.1:18995 --contexts 128 --concurrencies 1 8 64 --max-tokens 64 > /tmp/sweep_mtp.txt 2>&1
python3 /tmp/bench3.py --base http://127.0.0.1:18995 --contexts 512 --concurrencies 32 --max-tokens 64 >> /tmp/sweep_mtp.txt 2>&1
curl -s -m 10 http://127.0.0.1:18995/metrics 2>/dev/null | grep -E "spec_decode" | head -6 >> /tmp/sweep_mtp.txt
echo "=== done ===" >> /tmp/sweep_mtp.txt
