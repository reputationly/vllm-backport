#!/bin/bash
# Stage the image payload (files + SHA256SUMS) into image/payload/.
# Shared by build.sh (local) and .github/workflows/build-ernie55-image.yml.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../../../../.." && pwd)"
P="$HERE/payload"; rm -rf "$P"; mkdir -p "$P"
cp "$ROOT/vllm/v1/attention/ops/triton_mla_sparse_kernel.py" \
   "$ROOT/vllm/v1/attention/backends/mla/triton_mla_sparse.py" \
   "$ROOT/docs/deployment/ernie55-port/newbase/ernie_compat/rc5_native.py" \
   "$ROOT/docs/deployment/ernie55-port/newbase/baseline/vllm_ernie_pkg.tgz" \
   "$ROOT/docs/deployment/ernie55-port/regpatch.py" \
   "$ROOT/docs/deployment/ernie55-port/mend_dist.sh" \
   "$ROOT/docs/deployment/ernie55-port/mtp_validation.py" \
   "$HERE/hook_rc5.py" "$P/"
(cd "$P" && sha256sum * > SHA256SUMS && cat SHA256SUMS)
