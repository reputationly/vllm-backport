#!/bin/bash
# 建容器 + 装 payload + 起引擎（rank 由参数给），全部在一个脚本里，可并行
set -uo pipefail
RANK="${1:?}"; IP=$(hostname -I | awk '{print $1}'); PORT=$((19860 + RANK))
IMG=swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-dsv41-rc5-20261207-0ba926a0
docker rm -f m4 >/dev/null 2>&1
docker run -d --name m4 --gpus all --network host --ipc host --shm-size=64g \
  -v /root/Models:/root/Models -e VLLM_HOST_IP=$IP \
  -e NCCL_SOCKET_IFNAME=enp131s0f0 -e GLOO_SOCKET_IFNAME=enp131s0f0 \
  --entrypoint /bin/bash $IMG -c 'sleep infinity' >/dev/null
for f in vllm_ernie_pkg.tgz mend_dist.sh regpatch.py rc5_native.py mtp_validation.py \
         triton_mla_sparse_kernel.py triton_mla_sparse.py install_slice.sh; do
  docker cp "/root/$f" m4:/tmp/ >/dev/null 2>&1
done
bash /root/install_slice.sh m4 >/dev/null 2>&1
EXTRA=""; [ "$RANK" != "0" ] && EXTRA="--headless"
docker exec -d m4 bash -c "vllm serve /root/Models/ERNIE-5.5-Flash-Preview-BF16 \
  --served-model-name ernie55 --trust-remote-code --dtype bfloat16 \
  --quantization experts_int8 \
  --distributed-executor-backend mp --nnodes 5 --node-rank $RANK \
  --master-addr 10.0.0.229 --master-port 40400 $EXTRA \
  --tensor-parallel-size 4 --pipeline-parallel-size 5 \
  --max-model-len 65536 --block-size 256 \
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7 14 21 28 35 42 \
  --gpu-memory-utilization 0.85 --host $IP --port $PORT > /tmp/serve.log 2>&1"
echo "rank $RANK up on $IP:$PORT"
