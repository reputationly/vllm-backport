#!/bin/bash
export OMP_NUM_THREADS=4
rm -rf /w4a16/full43v2
python3 /tmp/wp3_fused.py --src /models/Models/ERNIE-5.5-Flash-Base-BF16 --out /w4a16/full43v2 --layers 43 --sym > /tmp/full43v2.log 2>&1
echo "rc=$?" >> /tmp/full43v2.log
python3 /tmp/fix_tok.py /w4a16/full43v2/tokenizer.json >> /tmp/full43v2.log 2>&1
du -sh /w4a16/full43v2 >> /tmp/full43v2.log 2>&1
