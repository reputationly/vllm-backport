#!/bin/bash
cd /tmp || exit 1
K=gpustack_8253d27d27c9ca15_42f83c01cfaaec807d063ea037c3c956
python3 /tmp/bench_prod.py --key "$K" --contexts 128 512 --concurrencies 1 4 8 --max-tokens 64 > /tmp/sweep_prod.txt 2>&1
python3 /tmp/bench_prod.py --key "$K" --contexts 1024 --concurrencies 1 4 --max-tokens 64 >> /tmp/sweep_prod.txt 2>&1
echo "=== done ===" >> /tmp/sweep_prod.txt
