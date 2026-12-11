#!/bin/bash
set -u
BASE=http://10.0.0.218:19880
DIR=/root/ernie_perf/cold
mkdir -p "$DIR"
node_ok() {
  [ "$(nvidia-smi -L 2>/dev/null | wc -l)" = 4 ] || return 1
  ! nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | grep -qv '^4 MiB$' || return 1
  ! docker ps --format '{{.Names}}' | grep -q -- '-run-0' || return 1
}
wait_idle() {
  for i in $(seq 1 30); do
    node_ok && return 0
    sleep 4
  done
  return 1
}
run_variant() {
  name=$1; envspec=$2; shift 2
  echo "$(date -u +%H:%M:%SZ) variant $name start" >> "$DIR/driver.log"
  if ! wait_idle; then
    echo "$name precheck_failed" >> "$DIR/driver.log"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$DIR/${name}.precheck" 2>&1
    docker ps --format '{{.Names}} {{.Image}}' >> "$DIR/${name}.precheck" 2>&1
    return 10
  fi
  bash /root/ernie_perf/start_slice.sh "$name" "$envspec" "$@"
  st=$(bash /root/ernie_perf/wait_slice.sh "$name" 1800)
  echo "$name wait=$st" >> "$DIR/driver.log"
  if [ "$st" = ready ]; then
    python3 /root/ernie_perf/cold_ttft.py "$BASE" slice8 32768 > "$DIR/${name}.warm.jsonl" 2> "$DIR/${name}.warm.err"
    echo "$name warm_rc=$?" >> "$DIR/driver.log"
    python3 /root/ernie_perf/cold_ttft.py "$BASE" slice8 32768,131072,250000,250000 > "$DIR/${name}.jsonl" 2> "$DIR/${name}.err"
    echo "$name bench_rc=$?" >> "$DIR/driver.log"
  else
    cp "/root/ernie_perf/logs/${name}.log" "$DIR/${name}.startup.log" 2>/dev/null || true
  fi
  bash /root/ernie_perf/stop_slice.sh > "$DIR/${name}.stop.txt" 2>&1
  sleep 5
  echo "$(date -u +%H:%M:%SZ) variant $name done" >> "$DIR/driver.log"
}
rm -f "$DIR/driver.log"
run_variant V0 '' 
run_variant V1 'ERNIE_VHA_AR_DTYPE=bf16'
run_variant V2 'ERNIE_INDEXER_SHARDQ=1'
run_variant V4 '' --max-num-batched-tokens 8192
echo stage1_done >> "$DIR/driver.log"
