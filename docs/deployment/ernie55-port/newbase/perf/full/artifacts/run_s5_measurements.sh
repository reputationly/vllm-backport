#!/bin/bash
set -u
cd /root/ernie_full
BASE=http://10.0.0.195:19880
st=$(bash wait_rank0.sh S5 2400); echo s5_wait=$st
[ "$st" = ready ] || exit 2
mkdir -p S5
grep 'KV cache size' S5_rank0.log > S5/kv.txt 2>/dev/null || true
grep -h '\[ernie-compat\]' S5_rank*.log > S5/compat_lines.txt 2>/dev/null || true
grep -h 'dsa layer ok' S5_rank*.log > S5/dsa_layer_ok.txt 2>/dev/null || true
grep -h 'uncovered=0 truncated=0' S5_rank*.log > S5/strict_load.txt 2>/dev/null || true
python3 cold_ttft.py "$BASE" ernie55 1048576 > S5/ttft.jsonl 2>S5/ttft.stderr
echo ttft_rc=$?
echo s5_measurements_done
