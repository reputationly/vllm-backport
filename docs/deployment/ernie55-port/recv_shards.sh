#!/bin/bash
# usage: DIR=target PORT=n bash recv_shards.sh
nc -l "$PORT" | tar xf - -C "$DIR"
