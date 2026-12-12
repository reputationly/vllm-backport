#!/bin/bash
# run_iq.sh BASE MODEL OUT IMG_DIR
set -u
BASE=$1; MODEL=$2; O=$3; export IMG_DIR=$4
cd "$(dirname "$0")"; mkdir -p "$O"
for s in a b; do python3 dump_lp.py --base "$BASE" --model "$MODEL" --prompts acc_prompts.jsonl --ppl-text ppl_corpus.txt --out $O/lp_$s.json > $O/lp_$s.log 2>&1; echo lp_${s}_rc=$?; done
for s in a b; do python3 long_lp.py "$BASE" "$MODEL" $O/long_$s.json 40000,120000 > $O/long_$s.log 2>&1; echo long_${s}_rc=$?; done
THINKING=0 MAXTOK=2048 python3 gsm8k_chat.py "$BASE" "$MODEL" gsm8k_test.jsonl $O/gsm8k.jsonl 1319 2 > $O/gsm8k.log 2>&1; echo gsm_rc=$?; tail -1 $O/gsm8k.log
python3 bench.py --out $O/bench --base "$BASE" --model "$MODEL" --perf 1m --reps 2 --acc --niah 32k,100k,300k,1m --img > $O/bench.log 2>&1; echo bench_rc=$?
echo IQ_DONE
