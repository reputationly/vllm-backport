#!/bin/bash
bad=0
for n in llm41 llm45 llm59 llm15 llm17; do
 out=$(ssh -o BatchMode=yes -o ConnectTimeout=4 "$n" 'echo -n mem=; nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd, -; echo -n " run0="; docker ps --format "{{.Names}}" | grep -c -- "-run-0"; echo -n " gpu="; nvidia-smi -L | wc -l' 2>/dev/null)
 echo "$n $out"
 echo "$out" | grep -q 'run0=0' || bad=1
 echo "$out" | grep -q 'gpu=4' || bad=1
 echo "$out" | grep -q '4 MiB,4 MiB,4 MiB,4 MiB' || bad=1
done
exit $bad
