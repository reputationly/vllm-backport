#!/bin/bash
# install_slice.sh <container> —— 装插件 + compat + 打补丁 kernel/impl，并逐个校验 sha256
# 用法：先 docker cp 下列文件到容器 /tmp，再在宿主执行本脚本
set -euo pipefail
C="${1:?container}"; D=/usr/local/lib/python3.12/dist-packages
declare -A EXPECT=(
  [rc5_native.py]="$D/vllm_ernie/rc5_native.py"
  [mtp_validation.py]="$D/vllm/model_executor/model_loader/mtp_validation.py"
  [triton_mla_sparse_kernel.py]="$D/vllm/v1/attention/ops/triton_mla_sparse_kernel.py"
  [triton_mla_sparse.py]="$D/vllm/v1/attention/backends/mla/triton_mla_sparse.py"
)
docker exec "$C" bash -c "cd $D && rm -rf vllm_ernie && tar xzf /tmp/vllm_ernie_pkg.tgz && mv vllm_ernie_pkg vllm_ernie"
docker exec "$C" cp /tmp/rc5_native.py "$D/vllm_ernie/"
docker exec "$C" cp /tmp/mtp_validation.py "$D/vllm/model_executor/model_loader/"
docker exec "$C" cp /tmp/triton_mla_sparse_kernel.py "$D/vllm/v1/attention/ops/"
docker exec "$C" cp /tmp/triton_mla_sparse.py "$D/vllm/v1/attention/backends/mla/"
docker exec "$C" bash /tmp/mend_dist.sh >/dev/null
docker exec "$C" python3 /tmp/regpatch.py >/dev/null
docker exec "$C" bash -c "P=$D/vllm_ernie/__init__.py; grep -q rc5_native \$P || python3 - <<PY
p=\"\$P\"; s=open(p).read()
a=\"    ernie5_5.register()\n\"
hook=\"    from . import rc5_native as _rc5_native\n    _rc5_native.apply()\n\"
assert a in s
s=s.replace(a, a+hook, 1); open(p,\"w\").write(s)
PY"
# 关键：逐个比对容器内文件与 /tmp 源文件，不一致即失败（此前正是漏了这一步）
for name in "${!EXPECT[@]}"; do
  a=$(docker exec "$C" sha256sum "${EXPECT[$name]}" | cut -d' ' -f1)
  b=$(docker exec "$C" sha256sum "/tmp/$name" | cut -d' ' -f1)
  if [ "$a" != "$b" ]; then
    echo "INSTALL MISMATCH $name: installed=$a source=$b" >&2; exit 1
  fi
  echo "verified $name ${a:0:12}"
done
