#!/bin/bash
set -u
BASE=http://10.0.0.218:19880
WORK=/root/ernie_perf/dumps/work
OUT=/root/ernie_perf/dumps
mkdir -p "$OUT" /root/ernie_perf/topk
precheck() {
  [ "$(nvidia-smi -L | wc -l)" = 4 ] || { echo precheck_fail_gpu_count; exit 10; }
  nvidia-smi --query-gpu=memory.used --format=csv,noheader | grep -qv '^4 MiB$' && { echo precheck_fail_gpu_mem; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 11; }
  docker ps --format '{{.Names}}' | grep -q -- '-run-0' && { echo precheck_fail_run0; exit 12; }
}
copydump() {
  dst=$1
  rm -rf "$dst"; mkdir -p "$dst"
  cp -a "$WORK"/. "$dst"/ 2>/dev/null || true
  echo files=$(find "$dst" -type f | wc -l) > "$dst.count"
}
precheck
bash /root/ernie_perf/slice_container.sh
# Baseline: two identical requests, moving the dump directory between them.
bash /root/ernie_perf/start_slice.sh topk_base ERNIE_DUMP_TOPK=$WORK --no-enable-prefix-caching
st=$(bash /root/ernie_perf/wait_slice.sh topk_base 1800); echo base_wait=$st
[ "$st" = ready ] || exit 20
rm -rf "$WORK"; mkdir -p "$WORK"
python3 /root/ernie_perf/send_fixed16k.py "$BASE" slice8 > /root/ernie_perf/topk/base_send1.json
copydump /root/ernie_perf/dumps/base_a
rm -rf "$WORK"; mkdir -p "$WORK"
python3 /root/ernie_perf/send_fixed16k.py "$BASE" slice8 > /root/ernie_perf/topk/base_send2.json
copydump /root/ernie_perf/dumps/base_b
bash /root/ernie_perf/stop_slice.sh > /root/ernie_perf/topk/base_stop.txt
sleep 5
precheck
# ShardQ: one identical request.
bash /root/ernie_perf/start_slice.sh topk_shardq ERNIE_DUMP_TOPK=$WORK,ERNIE_INDEXER_SHARDQ=1 --no-enable-prefix-caching
st=$(bash /root/ernie_perf/wait_slice.sh topk_shardq 1800); echo shardq_wait=$st
[ "$st" = ready ] || exit 21
rm -rf "$WORK"; mkdir -p "$WORK"
python3 /root/ernie_perf/send_fixed16k.py "$BASE" slice8 > /root/ernie_perf/topk/shardq_send1.json
copydump /root/ernie_perf/dumps/shardq
bash /root/ernie_perf/stop_slice.sh > /root/ernie_perf/topk/shardq_stop.txt
# Compare inside the image because torch is needed.
docker exec ernie_slice python3 /root/ernie_perf/compare_topk.py /root/ernie_perf/dumps/base_a /root/ernie_perf/dumps/base_b /root/ernie_perf/topk/base_vs_base.jsonl > /root/ernie_perf/topk/base_vs_base.stdout 2>&1
echo $? > /root/ernie_perf/topk/base_vs_base.rc
docker exec ernie_slice python3 /root/ernie_perf/compare_topk.py /root/ernie_perf/dumps/base_a /root/ernie_perf/dumps/shardq /root/ernie_perf/topk/base_vs_shardq.jsonl > /root/ernie_perf/topk/base_vs_shardq.stdout 2>&1
echo $? > /root/ernie_perf/topk/base_vs_shardq.rc
echo topk_done
