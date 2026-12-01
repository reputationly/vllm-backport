#!/bin/bash
# gpu50 -> gpu41: send shards not yet present, in 4 parallel streams
SRC=/root/ernie_w4a16/ERNIE-5.5-Flash-Base-W4A16
DST_IP=29.165.149.224
cd "$SRC" || exit 1
mapfile -t MISSING < <(ls | awk -F'[-.]' '/^model-[0-9]+-of-[0-9]+\.safetensors$/ {n=$2+0; if (n>=86) print} ; /index\.json$|^config\.json$|^quantize_config\.json$|tokenizer|generation_config/ {print}')
echo "missing_count=${#MISSING[@]}"
i=0
for f in "${MISSING[@]}"; do
  port=$((10001 + i % 4))
  tar cf - "$f" 2>/dev/null | nc "$DST_IP" "$port" &
  i=$((i+1))
  if [ $((i % 4)) -eq 0 ]; then wait; fi
done
wait
echo "delta_send_done"
