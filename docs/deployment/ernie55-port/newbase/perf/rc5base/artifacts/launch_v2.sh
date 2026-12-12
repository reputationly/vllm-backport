#!/bin/bash
set -euo pipefail
SERVER=$1; ENV=${2:-}; shift 2 2>/dev/null || shift $#
EXTRAQ=""; if [ $# -gt 0 ]; then printf -v EXTRAQ '%q ' "$@"; fi
nodes=(llm41 llm45 llm59 llm15 llm17)
pids=()
for i in 0 1 2 3 4; do
  n=${nodes[$i]}
  ssh -o BatchMode=yes "$n" "/root/ernie_v2/start_rank.sh $i '$SERVER' '$ENV' $EXTRAQ" > "/tmp/ernie_v2/${SERVER}_launch_r${i}.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
cat /tmp/ernie_v2/${SERVER}_launch_r*.log
exit $rc
