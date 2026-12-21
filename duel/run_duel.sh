#!/bin/bash
# On the RunPod GPU host: 4 duplicate matches (6max|varied x full|spin), SHARDS shards each, then stop this pod (runpodctl, pod credentials from PID 1).
# usage: nohup ./run_duel.sh DEALS SHARDS > run_duel.log 2>&1 &
DEALS=${1:-1500}; SHARDS=${2:-3}; cd /workspace/poker/duel; mkdir -p out
for T in 6max varied; do
  ST=fixed; [ $T = varied ] && ST=varied
  for M in full spin; do
    for k in $(seq 0 $((SHARDS-1))); do
      python duel.py --model $M --stacks $ST --deals $DEALS --shard $k --shards $SHARDS --dir out/$T/$M/s$k >> out/log_${T}_${M}_$k.txt 2>&1 &
    done
  done
done
echo "launched $(date -u +%T): deals=$DEALS shards=$SHARDS"; wait; echo "ALL_DONE $(date -u +%T)"
sleep 120                                                     # let the VPS copy the final state files
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null 2>&1; runpodctl stop pod "$RUNPOD_POD_ID"; echo "stop requested $(date -u +%T)"
