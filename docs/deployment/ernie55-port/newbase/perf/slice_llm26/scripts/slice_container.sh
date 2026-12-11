#!/bin/bash
set -e
T=swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-ernie55-newbase-20261209-487635cc1c
docker rm -f ernie_slice >/dev/null 2>&1 || true
docker run -d --name ernie_slice --gpus all --network host --ipc host --shm-size=64g \
  -v /root/Models:/root/Models \
  -v /root/ernie_perf:/root/ernie_perf \
  -v /root/ernie_perf/rc5_native.py:/usr/local/lib/python3.12/dist-packages/vllm_ernie/rc5_native.py:ro \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
  --entrypoint /bin/bash "$T" -c 'sleep infinity' >/dev/null
echo ernie_slice_ready
