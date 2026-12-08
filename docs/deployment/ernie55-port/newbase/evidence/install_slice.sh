#!/bin/bash
# install_slice.sh <container> —— 装插件 + compat + 打补丁 kernel + mtp shim
set -uo pipefail
C="${1:?container}"; D=/usr/local/lib/python3.12/dist-packages
docker exec "$C" bash -c "cd $D && rm -rf vllm_ernie && tar xzf /tmp/vllm_ernie_pkg.tgz && mv vllm_ernie_pkg vllm_ernie" || exit 1
docker exec "$C" cp /tmp/rc5_native.py "$D/vllm_ernie/"
docker exec "$C" cp /tmp/mtp_validation.py "$D/vllm/model_executor/model_loader/"
docker exec "$C" cp /tmp/triton_mla_sparse_kernel.py "$D/vllm/v1/attention/ops/"
docker exec "$C" cp /tmp/triton_mla_sparse.py "$D/vllm/v1/attention/backends/mla/"
docker exec "$C" bash /tmp/mend_dist.sh 2>&1 | tail -1
docker exec "$C" python3 /tmp/regpatch.py 2>&1 | tail -1
docker exec "$C" bash -c "P=$D/vllm_ernie/__init__.py; grep -q rc5_native \$P || python3 - <<PY
p=\"\$P\"; s=open(p).read()
a=\"    ernie5_5.register()\n\"
hook=\"    from . import rc5_native as _rc5_native\n    _rc5_native.apply()\n\"
assert a in s
s=s.replace(a, a+hook, 1); open(p,\"w\").write(s); print(\"hooked\")
PY"
docker exec "$C" bash -c "python3 -c \"import vllm.plugins as P; P.load_general_plugins(); print('plugin_ok')\"" 2>&1 | tail -2
