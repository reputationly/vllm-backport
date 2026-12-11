#!/bin/bash
set -u
cd /root/ernie_full
BASE=http://10.0.0.195:19880
st=$(bash wait_rank0.sh S1 2400); echo s1_wait=$st
[ "$st" = ready ] || exit 2
mkdir -p S1
grep 'KV cache size' S1_rank0.log > S1/kv.txt 2>/dev/null || true
grep -h '\[ernie-compat\]' S1_rank*.log > S1/compat_lines.txt 2>/dev/null || true
grep -h 'dsa layer ok' S1_rank*.log > S1/dsa_layer_ok.txt 2>/dev/null || true
grep -h 'uncovered=0 truncated=0' S1_rank*.log > S1/strict_load.txt 2>/dev/null || true
rm -f S1/decode_c1.jsonl S1/decode_c8.jsonl
python3 decode_bench.py "$BASE" ernie55 S1/decode_c1.jsonl 1 0 > S1/decode_c1.stdout 2>S1/decode_c1.stderr
echo c1_rc=$?
python3 decode_bench.py "$BASE" ernie55 S1/decode_c8.jsonl 8 0 > S1/decode_c8.stdout 2>S1/decode_c8.stderr
echo c8_rc=$?
python3 greedy_capture.py "$BASE" ernie55 S1/greedy_a.jsonl > S1/greedy_a.stdout 2>&1
python3 greedy_capture.py "$BASE" ernie55 S1/greedy_b.jsonl > S1/greedy_b.stdout 2>&1
python3 dump_lp.py --base "$BASE" --model ernie55 --prompts acc_prompts.jsonl --ppl-text ppl_corpus.txt --out S1/lp_a.json > S1/dump_lp_a.stdout 2>S1/dump_lp_a.stderr
echo lp_a_rc=$?
python3 dump_lp.py --base "$BASE" --model ernie55 --prompts acc_prompts.jsonl --ppl-text ppl_corpus.txt --out S1/lp_b.json > S1/dump_lp_b.stdout 2>S1/dump_lp_b.stderr
echo lp_b_rc=$?
python3 cold_ttft.py "$BASE" ernie55 131072,1048576 > S1/ttft.jsonl 2>S1/ttft.stderr
echo ttft_rc=$?
echo s1_measurements_done
