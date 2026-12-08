#!/bin/bash
# 每个负对照：重建容器 → 起引擎（独立端口）→ 用 /health 判定就绪 → 取 logprobs → 记录
# 重建容器是为了彻底避免"上一个引擎还占着 GPU/端口"那类假失败。
set -uo pipefail
IMG=swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-dsv41-rc5-20261207-0ba926a0
NODE_IP=10.0.0.153
PROMPT='The quick brown fox jumps over the lazy dog, and then it runs away into the green forest near the river where nobody can find it.'
PAYLOAD="vllm_ernie_pkg.tgz mend_dist.sh regpatch.py rc5_native.py mtp_validation.py triton_mla_sparse_kernel.py triton_mla_sparse.py install_slice.sh"
BASE_PORT=19910
i=0
for FAULT in baseline sink_off dsa_skip vha_off gate_off indexer_off; do
  i=$((i + 1)); PORT=$((BASE_PORT + i))
  C="m3c_${FAULT}"
  docker rm -f "$C" >/dev/null 2>&1
  docker run -d --name "$C" --gpus all --network host --ipc host --shm-size=32g \
    -v /root/Models:/root/Models -e VLLM_HOST_IP=$NODE_IP --entrypoint /bin/bash "$IMG" -c 'sleep infinity' >/dev/null
  for f in $PAYLOAD; do docker cp "/root/$f" "$C:/tmp/" >/dev/null 2>&1; done
  bash /root/install_slice.sh "$C" >/dev/null 2>&1 || { echo "$FAULT INSTALL_FAILED"; continue; }
  ENVF=""; [ "$FAULT" != "baseline" ] && ENVF="ERNIE_FAULT=$FAULT"
  docker exec -d "$C" bash -c "$ENVF vllm serve /root/Models/ERNIE-5.5-Slice8 \
    --served-model-name slice8 --trust-remote-code --dtype bfloat16 \
    --tensor-parallel-size 4 --pipeline-parallel-size 1 --enforce-eager \
    --distributed-executor-backend mp --max-model-len 4096 --block-size 256 \
    --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7 \
    --gpu-memory-utilization 0.80 --host $NODE_IP --port $PORT > /tmp/serve.log 2>&1"
  ready=0
  for _ in $(seq 1 60); do
    sleep 10
    code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://$NODE_IP:$PORT/health" || true)
    [ "$code" = "200" ] && { ready=1; break; }
    docker exec "$C" grep -q "initialization failed" /tmp/serve.log 2>/dev/null && break
  done
  if [ "$ready" != "1" ]; then echo "$FAULT NOT_READY"; docker rm -f "$C" >/dev/null 2>&1; continue; fi
  if [ "$FAULT" != "baseline" ] && ! docker exec "$C" grep -q "fault injected: $FAULT" /tmp/serve.log; then
    echo "$FAULT FAULT_NOT_APPLIED"; docker rm -f "$C" >/dev/null 2>&1; continue
  fi
  curl -s -m 120 "http://$NODE_IP:$PORT/v1/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"slice8\",\"prompt\":\"$PROMPT\",\"max_tokens\":1,\"temperature\":0,\"echo\":true,\"logprobs\":5}" \
    > "/root/m3g_${FAULT}.json"
  echo "$FAULT OK port=$PORT"
  docker rm -f "$C" >/dev/null 2>&1
  sleep 5
done
