#!/bin/bash
# On the Vast GPU host: kev4b-merged in the same duplicate matches (6max fixed + varied), same seed/opponents as full/spin.
# Needs kev4b-full on :8011 (the regulars sample from it) and kev4b-merged on :8012. usage: ./run_duel_merged.sh DEALS SHARDS (in tmux)
DEALS=${1:-1500}; SHARDS=${2:-3}; cd /workspace/poker/duel; mkdir -p out; source /venv/main/bin/activate
for T in 6max varied; do
  ST=fixed; [ $T = varied ] && ST=varied
  for k in $(seq 0 $((SHARDS-1))); do
    python duel.py --opponents ${OPP:-reg80,reg80,reg75,reg75,tag} --model merged --stacks $ST --deals $DEALS --shard $k --shards $SHARDS --dir out/$T/merged/s$k >> out/log_${T}_merged_$k.txt 2>&1 &
  done
done
echo "launched $(date -u +%T): merged deals=$DEALS shards=$SHARDS"; wait; echo "MERGED_DUEL_DONE $(date -u +%T)"
