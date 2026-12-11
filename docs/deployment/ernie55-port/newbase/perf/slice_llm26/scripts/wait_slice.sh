#!/bin/bash
NAME=$1
TIMEOUT=${2:-1800}
LOG=/root/ernie_perf/logs/${NAME}.log
START=$(date +%s)
while true; do
  if [ -f "$LOG" ]; then
    grep -q 'Application startup complete' "$LOG" && { echo ready; exit 0; }
    grep -q 'Traceback (most recent call last)' "$LOG" && { echo traceback; exit 2; }
  fi
  if ! docker exec ernie_slice pgrep -f '[v]llm serve' >/dev/null 2>&1; then
    echo process-exited
    exit 3
  fi
  NOW=$(date +%s)
  [ $((NOW-START)) -gt "$TIMEOUT" ] && { echo timeout; exit 4; }
  sleep 10
done
