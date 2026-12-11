#!/bin/bash
set -u
BASE=http://10.0.0.218:19880
WORK=/root/ernie_perf/dumps/work
precheck() {
  [ "$(nvidia-smi -L | wc -l)" = 4 ] || { echo precheck_fail_gpu_count; exit 10; }
  nvidia-smi --query-gpu=memory.used --format=csv,noheader | grep -qv '^4 MiB$' && { echo precheck_fail_gpu_mem; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 11; }
  docker ps --format '{{.Names}}' | grep -q -- '-run-0' && { echo precheck_fail_run0; exit 12; }
}
precheck
bash /root/ernie_perf/start_slice.sh topk_shardq ERNIE_DUMP_TOPK=$WORK,ERNIE_INDEXER_SHARDQ=1 --no-enable-prefix-caching
st=$(bash /root/ernie_perf/wait_slice.sh topk_shardq 1800); echo shardq_wait=$st
[ "$st" = ready ] || exit 21
rm -rf "$WORK"; mkdir -p "$WORK"
python3 /root/ernie_perf/send_fixed16k.py "$BASE" slice8 > /root/ernie_perf/topk/shardq_send1.json
rm -rf /root/ernie_perf/dumps/shardq; mkdir -p /root/ernie_perf/dumps/shardq
cp -a "$WORK"/. /root/ernie_perf/dumps/shardq/ 2>/dev/null || true
echo files=$(find /root/ernie_perf/dumps/shardq -type f | wc -l) > /root/ernie_perf/dumps/shardq.count
bash /root/ernie_perf/stop_slice.sh > /root/ernie_perf/topk/shardq_stop.txt 2>&1
docker exec ernie_slice python3 /root/ernie_perf/compare_topk.py /root/ernie_perf/dumps/base_a /root/ernie_perf/dumps/shardq /root/ernie_perf/topk/base_vs_shardq.jsonl > /root/ernie_perf/topk/base_vs_shardq.stdout 2>&1
echo $? > /root/ernie_perf/topk/base_vs_shardq.rc
echo topk_shardq_done
