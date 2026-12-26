#!/usr/bin/env bash
# Launch one node of the six-node Ling-3.3-flash smoke test on the v035 A100 image.
set -euo pipefail

RANK=${1:?usage: launch_rank.sh <0..5>}
case "$RANK" in
  0) IP=10.0.0.52 ;;
  1) IP=10.0.0.101 ;;
  2) IP=10.0.0.106 ;;
  3) IP=10.0.0.129 ;;
  4) IP=10.0.0.205 ;;
  5) IP=10.0.0.226 ;;
  *) echo "bad rank: $RANK" >&2; exit 2 ;;
esac

IMG=crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-backport:arm64-sm80-v035-20261223-2257-1d9c0f28
OVERLAY=/root/Models/_ling33_test/vllm
NAME=ling33-tp4pp6-r$RANK

docker rm -f "$NAME" >/dev/null 2>&1 || true

EXTRA=()
if [ "$RANK" -ne 0 ]; then EXTRA+=(--headless); fi
if [ "${2:-}" = "dummy" ]; then EXTRA+=(--load-format dummy); fi

docker run -d --name "$NAME" \
  --gpus all --network host --ipc host --privileged \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /root/Models:/root/Models:ro \
  -v "$OVERLAY":/usr/local/lib/python3.14/dist-packages/vllm:ro \
  -v /root/ling33_test/triton_r$RANK:/root/.triton \
  -e VLLM_HOST_IP="$IP" \
  -e NCCL_SOCKET_IFNAME==enp131s0f0 \
  -e GLOO_SOCKET_IFNAME=enp131s0f0 \
  -e TP_SOCKET_IFNAME=enp131s0f0 \
  -e NCCL_IB_HCA=mlx5_0,mlx5_2 \
  -e NCCL_IB_GID_INDEX=3 \
  -e NCCL_ALGO=Ring \
  -e NCCL_PROTO=Simple \
  -e NCCL_CROSS_NIC=0 \
  -e NCCL_IB_TIMEOUT=22 \
  -e NCCL_NET_GDR_LEVEL=LOC \
  -e NCCL_DEBUG=INFO \
  -e TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600 \
  -e NCCL_TIMEOUT=3600 \
  -e OMP_NUM_THREADS=8 \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
  -e VLLM_MAX_STOP_STRINGS=64 \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e PYTHONUNBUFFERED=1 \
  --entrypoint vllm "$IMG" serve /root/Models/Ling-3.3-flash \
    --served-model-name ling-3.3-flash \
    --tensor-parallel-size 4 --pipeline-parallel-size 6 \
    --distributed-executor-backend mp \
    --nnodes 6 --node-rank "$RANK" \
    --master-addr 10.0.0.52 --master-port 42035 \
    --host 0.0.0.0 --port 8000 \
    --max-model-len 1048576 --gpu-memory-utilization 0.92 \
    --max-num-seqs 8 --max-num-batched-tokens 8192 --block-size 128 \
    --disable-extensible-kv-cache \
    --trust-remote-code --disable-custom-all-reduce \
    --moe-backend marlin \
    --enable-auto-tool-choice --reasoning-parser ling3 --tool-call-parser ling3 \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --distributed-timeout-seconds 3600 --cpu-distributed-timeout-seconds 3600 \
    "${EXTRA[@]}"
