#!/bin/bash
nodes=(llm41 llm45 llm59 llm15 llm17)
for n in "${nodes[@]}"; do ssh -o BatchMode=yes "$n" '/root/ernie_v2/stop_rank.sh; echo "'$n'_stopped"' & done
wait
