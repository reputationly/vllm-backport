#!/bin/bash
# usage: ROLE=head|worker NODE_IP=10.0.0.x bash mknode_rc5.sh
set -euo pipefail
ROLE=${ROLE:?}; NODE_IP=${NODE_IP:?}
NAME="${NAME:-ernie-bench}"
IMG=${IMG:-swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-dsv41-rc5-20261207-0ba926a0}
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus all --network host --ipc host --shm-size=32g \
  --device /dev/infiniband --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /root/Models:/models/Models:ro \
  -e NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3 -e NCCL_IB_GID_INDEX=3 \
  -e NCCL_SOCKET_IFNAME=enp131s0f0 -e GLOO_SOCKET_IFNAME=enp131s0f0 \
  -e VLLM_HOST_IP="$NODE_IP" -e NCCL_ALGO=Ring -e NCCL_PROTO=Simple \
  --entrypoint /bin/bash "$IMG" -c 'sleep infinity' >/dev/null
echo "created $NAME ($ROLE) on $NODE_IP"
