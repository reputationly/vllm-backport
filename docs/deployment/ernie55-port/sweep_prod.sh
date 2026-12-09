#!/bin/bash
cd /tmp || exit 1
K="${GPUSTACK_API_KEY:?set GPUSTACK_API_KEY}"
python3 /tmp/bench_prod.py --key "$K" --contexts 128 512 --concurrencies 1 4 8 --max-tokens 64 > /tmp/sweep_prod.txt 2>&1
python3 /tmp/bench_prod.py --key "$K" --contexts 1024 --concurrencies 1 4 --max-tokens 64 >> /tmp/sweep_prod.txt 2>&1
echo "=== done ===" >> /tmp/sweep_prod.txt
