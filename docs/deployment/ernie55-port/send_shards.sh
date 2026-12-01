#!/bin/bash
# usage: LIST=file DEST=ip PORT=n bash send_shards.sh
SRC=/root/ernie_out/ERNIE-5.5-Flash-Base-W4A16
tar cf - -C "$SRC" -T "$LIST" | nc "$DEST" "$PORT"
