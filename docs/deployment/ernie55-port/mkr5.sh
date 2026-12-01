#!/bin/bash
export OMP_NUM_THREADS=4
python3 /tmp/wp3_fused.py --out /w4a16/r5 --layers 4 --sym > /tmp/r5.log 2>&1
echo "rc=$?" >> /tmp/r5.log
python3 /tmp/fix_tok.py /w4a16/r5/tokenizer.json >> /tmp/r5.log 2>&1
