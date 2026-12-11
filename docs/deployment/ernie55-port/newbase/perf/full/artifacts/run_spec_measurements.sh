#!/bin/bash
set -u
SERVER=$1
cd /root/ernie_full
BASE=http://10.0.0.195:19880
st=$(bash wait_rank0.sh "$SERVER" 2400); echo ${SERVER}_wait=$st
[ "$st" = ready ] || exit 2
mkdir -p "$SERVER"
grep 'KV cache size' ${SERVER}_rank0.log > $SERVER/kv.txt 2>/dev/null || true
grep -h '\[ernie-compat\]' ${SERVER}_rank*.log > $SERVER/compat_lines.txt 2>/dev/null || true
grep -h 'dsa layer ok' ${SERVER}_rank*.log > $SERVER/dsa_layer_ok.txt 2>/dev/null || true
grep -h 'uncovered=0 truncated=0' ${SERVER}_rank*.log > $SERVER/strict_load.txt 2>/dev/null || true
grep -m2 -E 'speculative_config|num_speculative_tokens|Speculative' ${SERVER}_rank0.log > $SERVER/spec_config_lines.txt 2>/dev/null || true
rm -f $SERVER/decode_c1.jsonl $SERVER/decode_c8.jsonl
curl -sS "$BASE/metrics" > $SERVER/metrics_before_c1.txt 2>$SERVER/metrics_before_c1.err || true
python3 decode_bench.py "$BASE" ernie55 $SERVER/decode_c1.jsonl 1 0 > $SERVER/decode_c1.stdout 2>$SERVER/decode_c1.stderr
echo c1_rc=$?
curl -sS "$BASE/metrics" > $SERVER/metrics_after_c1.txt 2>$SERVER/metrics_after_c1.err || true
curl -sS "$BASE/metrics" > $SERVER/metrics_before_c8.txt 2>$SERVER/metrics_before_c8.err || true
python3 decode_bench.py "$BASE" ernie55 $SERVER/decode_c8.jsonl 8 0 > $SERVER/decode_c8.stdout 2>$SERVER/decode_c8.stderr
echo c8_rc=$?
curl -sS "$BASE/metrics" > $SERVER/metrics_after_c8.txt 2>$SERVER/metrics_after_c8.err || true
python3 greedy_capture.py "$BASE" ernie55 $SERVER/greedy.jsonl > $SERVER/greedy.stdout 2>&1
echo greedy_rc=$?
echo ${SERVER}_measurements_done
