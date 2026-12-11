#!/bin/bash
SERVER=$1; TIMEOUT=${2:-2400}
LOG=/root/ernie_full/${SERVER}_rank0.log
START=$(date +%s)
while true; do
  [ -f "$LOG" ] && grep -q 'Application startup complete' "$LOG" && { echo ready; exit 0; }
  [ -f "$LOG" ] && grep -q 'Traceback (most recent call last)' "$LOG" && { echo traceback; exit 2; }
  if ! docker exec ernie_full pgrep -f '[v]llm serve' >/dev/null 2>&1; then echo process-exited; exit 3; fi
  [ $(( $(date +%s) - START )) -gt "$TIMEOUT" ] && { echo timeout; exit 4; }
  sleep 10
done
