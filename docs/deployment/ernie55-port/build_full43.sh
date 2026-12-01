#!/bin/bash
export OMP_NUM_THREADS=4
python3 /tmp/wp3_fused.py --out /w4a16/full43 --layers 43 > /tmp/full43.log 2>&1
echo "build_rc=$?" >> /tmp/full43.log
du -sh /w4a16/full43 >> /tmp/full43.log 2>&1
