#!/bin/bash
# run_v.sh SERVER STEPS...   steps: meta greedy2 lp2 lp decode gsm ttft:<lens>
set -u
SERVER=$1; shift
cd /root/ernie_v2
BASE=http://10.0.0.195:19880
st=$(bash wait_rank0.sh "$SERVER" 2400); echo ${SERVER}_wait=$st
[ "$st" = ready ] || { echo ${SERVER}_measurements_failed; exit 2; }
mkdir -p "$SERVER"; O=$SERVER
for step in "$@"; do
  case $step in
    meta)
      grep 'KV cache size' ${SERVER}_rank0.log > $O/kv.txt
      grep -h '\[ernie-compat\]' ${SERVER}_rank*.log > $O/compat_lines.txt
      grep -h 'dsa layer ok' ${SERVER}_rank*.log > $O/dsa_layer_ok.txt
      grep -h 'uncovered=0 truncated=0' ${SERVER}_rank*.log > $O/strict_load.txt
      grep -h -m1 'non-default args' ${SERVER}_rank0.log > $O/args.txt
      echo meta: kv=$(wc -l < $O/kv.txt) dsa=$(wc -l < $O/dsa_layer_ok.txt) strict=$(wc -l < $O/strict_load.txt) ;;
    greedy2)
      python3 greedy_capture.py "$BASE" ernie55 $O/greedy_a.jsonl > $O/greedy_a.stdout 2>&1; echo greedy_a_rc=$?
      python3 greedy_capture.py "$BASE" ernie55 $O/greedy_b.jsonl > $O/greedy_b.stdout 2>&1; echo greedy_b_rc=$? ;;
    greedy)
      python3 greedy_capture.py "$BASE" ernie55 $O/greedy_a.jsonl > $O/greedy_a.stdout 2>&1; echo greedy_rc=$? ;;
    lp2)
      for s in a b; do python3 dump_lp.py --base "$BASE" --model ernie55 --prompts acc_prompts.jsonl --ppl-text ppl_corpus.txt --out $O/lp_$s.json > $O/dump_lp_$s.stdout 2>$O/dump_lp_$s.stderr; echo lp_${s}_rc=$?; done ;;
    lp)
      python3 dump_lp.py --base "$BASE" --model ernie55 --prompts acc_prompts.jsonl --ppl-text ppl_corpus.txt --out $O/lp_a.json > $O/dump_lp_a.stdout 2>$O/dump_lp_a.stderr; echo lp_rc=$? ;;
    decode)
      for c in 1 8; do
        curl -sS "$BASE/metrics" > $O/metrics_before_c$c.txt 2>/dev/null
        python3 decode_bench.py "$BASE" ernie55 $O/decode_c$c.jsonl $c 0 > $O/decode_c$c.stdout 2>$O/decode_c$c.stderr; echo c${c}_rc=$?
        curl -sS "$BASE/metrics" > $O/metrics_after_c$c.txt 2>/dev/null
      done ;;
    gsm)
      curl -sS "$BASE/metrics" > $O/metrics_before_gsm.txt 2>/dev/null
      python3 gsm8k_chat.py "$BASE" ernie55 gsm8k_test.jsonl $O/gsm8k.jsonl 200 16 > $O/gsm8k.stdout 2>$O/gsm8k.stderr; echo gsm_rc=$?
      curl -sS "$BASE/metrics" > $O/metrics_after_gsm.txt 2>/dev/null
      tail -1 $O/gsm8k.stdout ;;
    ttft:*)
      python3 cold_ttft.py "$BASE" ernie55 ${step#ttft:} > $O/ttft.jsonl 2>$O/ttft.stderr; echo ttft_rc=$?; cat $O/ttft.jsonl ;;
  esac
done
echo ${SERVER}_measurements_done
