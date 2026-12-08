#!/bin/bash
# 在容器内安装 ERNIE 插件栈（插件包 + ernie_compat + 注册 + 补丁）
set -uo pipefail
C=${NAME:-ernie-bench}
for f in vllm_ernie_pkg.tgz ernie_compat_pkg.tgz regpatch.py mend_dist.sh patch_mapper.py patch_loader.py patch_renderer.py patch_parser.py patch_aux_pp.py patch_dspark_npredict.py; do
  docker cp "/root/$f" "$C:/tmp/" >/dev/null 2>&1 || { echo "cp fail $f"; exit 1; }
done
docker exec "$C" bash -c 'cd /usr/local/lib/python3.12/dist-packages && rm -rf vllm_ernie && tar xzf /tmp/vllm_ernie_pkg.tgz && mv vllm_ernie_pkg vllm_ernie' || exit 1
docker exec "$C" bash -c 'cd /tmp && rm -rf ernie_compat_pkg && tar xzf ernie_compat_pkg.tgz && uv pip install --system --no-deps -q ./ernie_compat_pkg' 2>&1 | tail -1
docker exec "$C" bash /tmp/mend_dist.sh 2>&1 | tail -1
docker exec "$C" python3 /tmp/regpatch.py 2>&1 | tail -1
for p in patch_mapper patch_loader patch_renderer patch_parser patch_aux_pp patch_dspark_npredict; do
  printf "%-24s " "$p"; docker exec "$C" python3 /tmp/$p.py 2>&1 | tail -1
done
docker exec "$C" bash -c 'python3 -c "import vllm.plugins as P; P.load_general_plugins(); from vllm.transformers_utils.config import _CONFIG_REGISTRY as R; print(\"ernie5_5_registered:\", \"ernie5_5_moe\" in R)"' 2>&1 | tail -1
