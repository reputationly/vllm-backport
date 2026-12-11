#!/bin/bash
set -u
cd /root/ernie_full
BASE=http://10.0.0.195:19880
st=$(bash wait_rank0.sh S4 2400); echo s4_wait=$st
[ "$st" = ready ] || exit 2
mkdir -p S4
grep 'KV cache size' S4_rank0.log > S4/kv.txt 2>/dev/null || true
grep -h '\[ernie-compat\]' S4_rank*.log > S4/compat_lines.txt 2>/dev/null || true
grep -h 'dsa layer ok' S4_rank*.log > S4/dsa_layer_ok.txt 2>/dev/null || true
grep -h 'uncovered=0 truncated=0' S4_rank*.log > S4/strict_load.txt 2>/dev/null || true
python3 dump_lp.py --base "$BASE" --model ernie55 --prompts acc_prompts.jsonl --ppl-text ppl_corpus.txt --out S4/lp.json > S4/dump_lp.stdout 2>S4/dump_lp.stderr
echo lp_rc=$?
python3 cold_ttft.py "$BASE" ernie55 131072,250000,1048576,1048576 > S4/ttft.jsonl 2>S4/ttft.stderr
echo ttft_rc=$?
echo s4_measurements_done
