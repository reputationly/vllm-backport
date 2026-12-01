#!/bin/bash
# 修复 vllm_ernie dist-info：确保 entry_points + 非空 RECORD（空 RECORD 会让 Distribution.files 抛 TypeError）
SP=/usr/local/lib/python3.12/dist-packages
D=$SP/vllm_ernie-0.1.0.dist-info
mkdir -p "$D"
cat > "$D/METADATA" <<EOF
Metadata-Version: 2.1
Name: vllm-ernie
Version: 0.1.0
Summary: ERNIE 5.5 plugin (installed from source tarball)
EOF
cat > "$D/entry_points.txt" <<EOF
[vllm.general_plugins]
ernie = vllm_ernie:register
EOF
cat > "$D/RECORD" <<EOF
vllm_ernie,,
vllm_ernie-0.1.0.dist-info/METADATA,,
vllm_ernie-0.1.0.dist-info/entry_points.txt,,
vllm_ernie-0.1.0.dist-info/RECORD,,
EOF
python3 - <<'PY'
import vllm.plugins as P
P.load_general_plugins()
from vllm.transformers_utils.config import _CONFIG_REGISTRY
print("ernie_registered:", "ernie5_5_moe" in _CONFIG_REGISTRY)
PY
