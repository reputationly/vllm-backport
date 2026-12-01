#!/bin/bash
# 回滚到旧插件（含我们的 4 个补丁），并检查补丁标记
SP=/usr/local/lib/python3.12/dist-packages
BK=$(ls -t /tmp/vllm_ernie_backup*.tgz 2>/dev/null | head -1)
if [ -z "$BK" ]; then echo "NO BACKUP"; exit 1; fi
cd "$SP" || exit 1
rm -rf vllm_ernie
tar xzf "$BK" || { echo "EXTRACT FAIL"; exit 2; }
echo "restored from $BK"
grep -c _ernie_dsa_norm_alias "$SP/vllm_ernie/models/ernie5_5/nvidia/model.py" 2>/dev/null || echo 0
grep -c _ernie_render_timeout_shim "$SP/vllm_ernie/models/ernie5_5/renderer.py" 2>/dev/null || echo 0
grep -c _ernie_parser_config_filter "$SP/vllm_ernie/models/ernie5_5/parser.py" 2>/dev/null || echo 0
PYTHONPATH= python3 -c "import vllm_ernie; print('import_ok')" 2>&1 | tail -1
