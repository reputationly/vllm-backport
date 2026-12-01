#!/bin/bash
# setup_node.sh <IP> <ROLE> — create container and install ERNIE plugin stack
set -uo pipefail
IP="$1"; ROLE="$2"; C="vllm-backport-${ROLE}"
ROLE="$ROLE" NODE_IP="$IP" bash /root/mknode3.sh || exit 1
for f in vllm_ernie_pkg.tgz ernie_compat_pkg.tgz regpatch.py patch_loader.py mkmd.sh; do
  docker cp "/root/$f" "$C:/tmp/" >/dev/null || { echo "cp fail $f"; exit 1; }
done
docker exec "$C" bash -c 'cd /usr/local/lib/python3.12/dist-packages && tar xzf /tmp/vllm_ernie_pkg.tgz && rm -rf vllm_ernie && mv vllm_ernie_pkg vllm_ernie' || exit 1
docker exec "$C" bash -c 'cd /tmp && rm -rf ernie_compat_pkg && tar xzf ernie_compat_pkg.tgz && uv pip install --system --no-deps -q ./ernie_compat_pkg' 2>&1 | tail -1
docker exec "$C" python3 /tmp/mkmd.sh 2>&1 | tail -1
docker exec "$C" python3 /tmp/regpatch.py 2>&1 | tail -1
docker exec "$C" python3 /tmp/patch_loader.py 2>&1 | tail -1
docker exec "$C" bash -c 'python3 -c "import vllm.plugins as P; P.load_general_plugins(); from vllm.transformers_utils.config import _CONFIG_REGISTRY; print(\"ernie_registered:\", \"ernie5_5_moe\" in _CONFIG_REGISTRY)"' 2>&1 | tail -1
