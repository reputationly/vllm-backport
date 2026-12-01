#!/bin/bash
export OMP_NUM_THREADS=4 ERNIE_NIBBLE_FLIP=1
python3 /tmp/wp3_fused.py --out /w4a16/flip4 --layers 4 --sym > /tmp/flip4.log 2>&1
echo rc=$? >> /tmp/mkflip4.log
python3 /tmp/fix_tok.py /w4a16/flip4/tokenizer.json >/dev/null
tail -1 /tmp/flip4.log
