#!/bin/bash
set -u
ENVSPEC=${1:-}
shift 1 2>/dev/null || true
BASE=http://10.0.0.218:19880
DIR=/root/ernie_perf/cold
mkdir -p "$DIR"
for i in $(seq 1 30); do
  [ "$(nvidia-smi -L 2>/dev/null | wc -l)" = 4 ] && \
  ! nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | grep -qv '^4 MiB$' && \
  ! docker ps --format '{{.Names}}' | grep -q -- '-run-0' && break
  sleep 4
done
echo "$(date -u +%H:%M:%SZ) variant V5 start" >> "$DIR/driver.log"
bash /root/ernie_perf/start_slice.sh V5cold "$ENVSPEC" "$@"
st=$(bash /root/ernie_perf/wait_slice.sh V5cold 1800)
echo "V5 wait=$st" >> "$DIR/driver.log"
if [ "$st" = ready ]; then
  python3 /root/ernie_perf/cold_ttft.py "$BASE" slice8 32768 > "$DIR/V5.warm.jsonl" 2> "$DIR/V5.warm.err"
  echo "V5 warm_rc=$?" >> "$DIR/driver.log"
  python3 /root/ernie_perf/cold_ttft.py "$BASE" slice8 32768,131072,250000,250000 > "$DIR/V5.jsonl" 2> "$DIR/V5.err"
  echo "V5 bench_rc=$?" >> "$DIR/driver.log"
else
  cp /root/ernie_perf/logs/V5cold.log "$DIR/V5.startup.log" 2>/dev/null || true
fi
bash /root/ernie_perf/stop_slice.sh > "$DIR/V5.stop.txt" 2>&1
echo "$(date -u +%H:%M:%SZ) variant V5 done" >> "$DIR/driver.log"
