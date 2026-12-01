#!/bin/bash
export ERNIE_SRC=/models/Models/ERNIE-5.5-Flash-Base-BF16
python3 /tmp/wp3_slice.py --out /w4a16/slice4 --layers 4 > /tmp/slice.log 2>&1
echo "rc=$?" >> /tmp/slice.log
du -sh /w4a16/slice4 >> /tmp/slice.log 2>&1
