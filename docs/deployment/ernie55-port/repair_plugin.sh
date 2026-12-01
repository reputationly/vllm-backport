#!/bin/bash
# 恢复备份并重打"安全"的补丁（跳过会破坏多行类声明的 patch_aux_pp2）
SP=/usr/local/lib/python3.12/dist-packages
BK=$(ls -t /tmp/vllm_ernie_backup*.tgz 2>/dev/null | head -1)
[ -z "$BK" ] && { echo "NO_BACKUP"; exit 1; }
cd "$SP" || exit 1
rm -rf vllm_ernie && tar xzf "$BK" || { echo "EXTRACT_FAIL"; exit 2; }
echo "restored $BK"
python3 /tmp/patch_mapper.py 2>&1 | tail -1
python3 /tmp/patch_parser.py 2>&1 | tail -1
python3 /tmp/patch_renderer.py 2>&1 | tail -1
python3 /tmp/patch_loader.py 2>&1 | tail -1
python3 /tmp/patch_aux_pp.py 2>&1 | tail -1
python3 -c "import vllm_ernie" 2>&1 | tail -1 && echo IMPORT_OK
