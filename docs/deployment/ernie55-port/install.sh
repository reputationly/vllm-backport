#!/bin/bash
# install.sh <container>  —— 在现网镜像的容器里装好 ERNIE 插件栈（含新镜像所需 shim）
set -uo pipefail
C="${1:?container name}"
D=/usr/local/lib/python3.12/dist-packages
for f in vllm_ernie_pkg.tgz ernie_compat_pkg.tgz regpatch.py mend_dist.sh \
         patch_mapper.py patch_loader.py patch_parser.py patch_aux_pp.py \
         patch_layer_types.py mtp_validation.py rc5_compat.py hook_compat.py; do
  docker cp "/root/payload/$f" "$C:/tmp/" >/dev/null 2>&1 || { echo "cp fail $f"; exit 1; }
done
docker exec "$C" bash -c "cd $D && rm -rf vllm_ernie && tar xzf /tmp/vllm_ernie_pkg.tgz && mv vllm_ernie_pkg vllm_ernie" || exit 1
docker exec "$C" bash -c 'cd /tmp && rm -rf ernie_compat_pkg && tar xzf ernie_compat_pkg.tgz && uv pip install --system --no-deps -q ./ernie_compat_pkg' 2>&1 | tail -1
docker exec "$C" bash /tmp/mend_dist.sh 2>&1 | tail -1
docker exec "$C" python3 /tmp/regpatch.py 2>&1 | tail -1
printf "%-22s " layer_types;      docker exec "$C" python3 /tmp/patch_layer_types.py 2>&1 | tail -1
printf "%-22s " mtp_validation;   docker exec "$C" cp /tmp/mtp_validation.py "$D/vllm/model_executor/model_loader/mtp_validation.py" && echo installed
for p in patch_mapper patch_loader patch_parser patch_aux_pp; do
  printf "%-22s " "$p"; docker exec "$C" python3 /tmp/$p.py 2>&1 | tail -1
done
printf "%-22s " rc5_compat;        docker exec "$C" cp /tmp/rc5_compat.py "$D/vllm_ernie/rc5_compat.py" && docker exec "$C" python3 /tmp/hook_compat.py 2>&1 | tail -1
docker exec "$C" bash -c 'python3 -c "import vllm.plugins as P; P.load_general_plugins(); from vllm.transformers_utils.config import _CONFIG_REGISTRY as R; print(\"ernie5_5_registered:\", \"ernie5_5_moe\" in R)"' 2>&1 | tail -1
