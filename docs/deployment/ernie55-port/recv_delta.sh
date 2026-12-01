#!/bin/bash
# 4 listeners on gpu41 receiving remaining shards into the artifact dir
D=/root/ernie_w4a16/ERNIE-5.5-Flash-Base-W4A16
for p in 10001 10002 10003 10004; do
  nohup bash -c "nc -l $p | tar xf - -C $D" >/tmp/recv_$p.log 2>&1 &
done
sleep 2
ss -lnt 2>/dev/null | grep -cE "1000[1-4]"
