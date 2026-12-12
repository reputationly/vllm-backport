#!/bin/bash
# run_iq2.sh BASE MODEL OUT N CONC THINKING MAXTOK
set -u
BASE=$1; MODEL=$2; O=$3; N=$4; C=$5; export THINKING=$6 MAXTOK=$7
cd "$(dirname "$0")"; mkdir -p "$O"
python3 dump_lp.py --base "$BASE" --model "$MODEL" --prompts acc_prompts.jsonl --ppl-text ppl_corpus.txt --out $O/lp_a.json > $O/lp_a.log 2>&1; echo lp_rc=$?
python3 long_lp.py "$BASE" "$MODEL" $O/long_a.json 40000,120000 > $O/long_a.log 2>&1; echo long_rc=$?
python3 gsm8k_chat.py "$BASE" "$MODEL" gsm8k_test.jsonl $O/gsm8k.jsonl $N $C > $O/gsm8k.log 2>&1; echo gsm_rc=$?; tail -1 $O/gsm8k.log
python3 bench.py --out $O/bench --base "$BASE" --model "$MODEL" --perf 1m --reps 2 --acc --niah 32k,300k,1m > $O/bench.log 2>&1; echo bench_rc=$?
echo IQ_DONE
