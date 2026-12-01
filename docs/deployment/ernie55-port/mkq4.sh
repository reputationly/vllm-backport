#!/bin/bash
export OMP_NUM_THREADS=4
python3 /tmp/wp3_fused.py --out /w4a16/fused4 --layers 4 > /tmp/mkq4.log 2>&1
echo "rc=$?" >> /tmp/mkq4.log
tail -2 /tmp/mkq4.log
