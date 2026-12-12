#!/bin/bash
# perfab.sh NAME "host1 host2 ..."   : bench old image, switch to unified on same GPUs, bench again
NAME=$1; HOSTS=$2
get() { ssh -o ConnectTimeout=10 m 'python3 /root/devin_gs_perfab.py status' 2>/dev/null | grep " ${NAME}-" | head -1; }
waitrun() {
  for i in $(seq 1 120); do
    line=$(get); st=$(echo "$line" | awk '{print $3}')
    [ "$st" = running ] && { echo "$line"; return 0; }
    [ "$st" = error ] && { echo "ERROR $line"; return 1; }
    sleep 30
  done; return 1
}
bench() { # tag line
  ip=$(echo "$2" | grep -o "10\.0\.0\.[0-9]* [0-9]*" | head -1 | awk '{print $1}'); port=$(echo "$2" | grep -o "10\.0\.0\.[0-9]* [0-9]*" | head -1 | awk '{print $2}')
  echo "$(date +%T) bench $1 at $ip:$port"
  ssh newapi-A100-0013 "cd /root/iq && python3 bench.py --out /root/iq/perfab_${NAME}_$1 --base http://$ip:$port --model $NAME --perf 1k,100k,300k,1m --reps 2 > /root/iq/perfab_${NAME}_$1.log 2>&1; grep -E 'perf' /root/iq/perfab_${NAME}_$1.log | cut -c1-140"
}
l=$(waitrun) || { echo "old failed: $l"; exit 1; }
bench old "$l"
for h in $HOSTS; do ssh -o ConnectTimeout=10 $h "for c in \$(docker ps -a --format '{{.Names}}' | grep '^${NAME}-'); do docker rm -f \$c >/dev/null 2>&1; done; echo \$(hostname) gpu=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd,)"; done
ssh m "python3 /root/devin_gs_perfab.py switch $NAME unified-rc5base-custom"
sleep 60
l=$(waitrun) || { echo "new failed: $l"; exit 1; }
bench new "$l"
echo PERFAB_DONE $NAME
