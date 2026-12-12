#!/bin/bash
# roll.sh MODEL_NAME : rolling switch to unified-rc5base-custom (N+1 surge, retire old one by one)
NAME=$1
NEWIMG=4413c3019d6f
hn() { case $1 in gpucheck-1-00*) echo "llmc${1:13:2}";; *) echo "$1";; esac; }
insts() { ssh -o ConnectTimeout=15 m "python3 /root/devin_gs_roll.py insts $NAME" 2>/dev/null; }
log() { echo "$(date +%T) [$NAME] $*"; }
OLD=$(insts | grep -v '^MODEL' | awk '{print $1}' | tr '\n' ' ')
N=$(echo $OLD | wc -w | tr -d ' ')
log "old instances: $OLD (N=$N)"
[ "$N" -ge 1 ] || { log "no instances"; exit 1; }
ssh m "python3 /root/devin_gs_roll.py prep $NAME"
verify_new() { # wait until COUNT new (non-old) instances are running and verified
  want=$1
  for t in $(seq 1 120); do
    lines=$(insts | grep -v '^MODEL')
    newlines=$(echo "$lines" | awk -v old=" $OLD " 'NF && index(old, " "$1" ")==0')
    bad=$(echo "$newlines" | grep -c " error ")
    [ "$bad" -gt 0 ] && { log "NEW INSTANCE ERROR: $(echo "$newlines" | grep ' error ')"; return 2; }
    nrun=$(echo "$newlines" | grep -c " running ")
    if [ "$nrun" -ge "$want" ]; then
      ok=1
      while read id iname st ip port nodes; do
        [ "$st" = running ] || continue
        main=$(hn $(echo $nodes | cut -d, -f1))
        img=$(ssh -n -o ConnectTimeout=10 $main "docker inspect -f '{{.Image}}' ${iname}-run-0 2>/dev/null" | cut -c8-19)
        resp=$(ssh -n -o ConnectTimeout=10 newapi-A100-0013 "curl -s -m 120 http://$ip:$port/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"$NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"1+1=? answer with a number\"}],\"max_tokens\":64,\"temperature\":0}' | python3 -c 'import json,sys;d=json.load(sys.stdin);m=d[\"choices\"][0][\"message\"];print(\"OK\", repr(((m.get(\"content\") or \"\")+(m.get(\"reasoning_content\") or \"\"))[:40]))' 2>&1 | tail -1")
        log "new $iname main=$main image=$img chat=$resp"
        [ "$img" = "$NEWIMG" ] || ok=0
        echo "$resp" | grep -q "^OK" || ok=0
      done <<< "$newlines"
      [ "$ok" = 1 ] && return 0
      log "verification failed, stopping"; return 3
    fi
    sleep 30
  done
  log "timeout waiting for $want new instances"; return 4
}
stop_inst() { # id
  line=$(insts | grep "^$1 "); iname=$(echo $line | awk '{print $2}'); nodes=$(echo $line | awk '{print $6}')
  for w in $(echo $nodes | tr ',' ' '); do h=$(hn $w); ssh -o ConnectTimeout=10 $h "for c in \$(docker ps -a --format '{{.Names}}' | grep '^${iname}-'); do docker rm -f \$c >/dev/null 2>&1; done; echo \$(hostname) gpu=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd,)"; done
  log "stopped containers of $iname on $nodes"
}
verify_new 1 || exit 1
i=0
for id in $OLD; do
  i=$((i+1))
  if [ $i -lt $N ]; then
    stop_inst $id; ssh m "python3 /root/devin_gs_roll.py delete $NAME $id"
    verify_new $((i+1)) || exit 1
  else
    stop_inst $id
    for t in $(seq 1 40); do st=$(insts | grep "^$id " | awk '{print $3}'); [ "$st" = error ] || [ -z "$st" ] && break; sleep 15; done
    log "last old $id state=${st:-gone}"
    ssh m "python3 /root/devin_gs_roll.py replicas $NAME $N"
    sleep 60
    still=$(insts | grep -c "^$id ")
    [ "$still" -gt 0 ] && { log "old $id still listed; deleting"; ssh m "python3 /root/devin_gs_roll.py delete $NAME $id"; sleep 60; }
  fi
done
sleep 30
insts
log "ROLL_DONE"
