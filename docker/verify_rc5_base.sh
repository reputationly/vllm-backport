#!/usr/bin/env bash
# Compare a rebuilt base image against the reference (production) image.
#
#   docker/verify_rc5_base.sh <new_image> <ref_image> [out_dir]
#
# Checks (PASS/FAIL each):
#   python-tree : sha256 of every non-binary file under the installed vllm
#                 package (ignores *.so, the vllm-rs binary, __pycache__,
#                 _version.py, and the macOS ._* files and stray
#                 docker/docs/rust/tests/vllm-rs dirs that hand patching left in
#                 the reference image)
#   pip-list    : `pip list --format=freeze`, ignoring the vllm version line
#   so-set      : relative paths of the compiled *.so files under vllm
#   runtime     : torch / CUDA / NCCL versions
#   sm80        : torch arch list and vllm/_C*.so both contain sm_80
set -euo pipefail

NEW="${1:?usage: $0 <new_image> <ref_image> [out_dir]}"
REF="${2:?usage: $0 <new_image> <ref_image> [out_dir]}"
OUT="${3:-$(mktemp -d /tmp/verify_rc5_base.XXXXXX)}"
mkdir -p "${OUT}"

run() {
  docker run --rm --entrypoint bash "$1" -c "$2"
}

PKG='PKG=$(python3 -c "import os,vllm;print(os.path.dirname(vllm.__file__))") && cd "$PKG"'
TREE="${PKG}"' && find . -type f ! -name "*.so" ! -name "*.pyc" ! -name "._*" \
  ! -path "*/__pycache__/*" ! -path "./_version.py" ! -path "./vllm-rs" ! -path "./docker/*" ! -path "./docs/*" ! -path "./rust/*" \
  ! -path "./tests/*" ! -path "./vllm-rs/*" -print0 | sort -z | xargs -0 sha256sum'
SOS="${PKG}"' && find . -name "*.so" ! -path "./vllm-rs/*" | sort'
PIPS='pip list --format=freeze 2>/dev/null | grep -v "^vllm==" | sort'
RUNTIME='python3 -c "import torch;print(\"torch\",torch.__version__);print(\"cuda\",torch.version.cuda);print(\"nccl\",torch.cuda.nccl.version())"'
SM80="${PKG}"' && python3 - <<EOF
import glob, torch
print("torch_arch", " ".join(torch.cuda.get_arch_list()))
for so in sorted(glob.glob("_C*.so")):
    print(so, "sm_80" if b"sm_80" in open(so, "rb").read() else "NO_SM80")
EOF'

status=0
check() {
  local name="$1" script="$2"
  run "${NEW}" "${script}" > "${OUT}/${name}.new"
  run "${REF}" "${script}" > "${OUT}/${name}.ref"
  if diff -u "${OUT}/${name}.ref" "${OUT}/${name}.new" > "${OUT}/${name}.diff"; then
    echo "PASS ${name}"
  else
    echo "FAIL ${name}  ($(grep -c '^[-+][^-+]' "${OUT}/${name}.diff") differing lines, see ${OUT}/${name}.diff)"
    status=1
  fi
}

check python-tree "${TREE}"
check pip-list "${PIPS}"
check so-set "${SOS}"
check runtime "${RUNTIME}"

run "${NEW}" "${SM80}" > "${OUT}/sm80.new"
if grep -q sm_80 "${OUT}/sm80.new" && ! grep -q NO_SM80 "${OUT}/sm80.new"; then
  echo "PASS sm80"
else
  echo "FAIL sm80  (see ${OUT}/sm80.new)"
  status=1
fi

echo "artifacts: ${OUT}"
exit "${status}"
