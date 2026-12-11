#!/bin/bash
set -u
ENVSPEC=${1:-}
shift 1 2>/dev/null || true
BASE=http://10.0.0.218:19880
DIR=/root/ernie_perf/prof
rm -rf "$DIR"; mkdir -p "$DIR"
PJSON='{"profiler":"torch","torch_profiler_dir":"/root/ernie_perf/prof","torch_profiler_with_stack":false}'
bash /root/ernie_perf/start_slice.sh V5 "$ENVSPEC" --profiler-config "$PJSON" "$@"
st=$(bash /root/ernie_perf/wait_slice.sh V5 1800); echo v5_wait=$st
[ "$st" = ready ] || exit 2
python3 /root/ernie_perf/send_prof64k.py "$BASE" slice8 4096 > /root/ernie_perf/V5_warm.json 2>/root/ernie_perf/V5_warm.err
curl -sS -X POST -H 'Content-Type: application/json' -d '{"profile_prefix":"v5_64k"}' "$BASE/start_profile" > /root/ernie_perf/start_profile.out 2>&1
python3 /root/ernie_perf/send_prof64k.py "$BASE" slice8 65536 > /root/ernie_perf/V5_profile_request.json 2>/root/ernie_perf/V5_profile_request.err
rc=$?
curl -sS -X POST "$BASE/stop_profile" > /root/ernie_perf/stop_profile.out 2>&1
sleep 8
bash /root/ernie_perf/stop_slice.sh > /root/ernie_perf/V5.stop.txt 2>&1
echo request_rc=$rc
echo files=$(find "$DIR" -type f | wc -l)
