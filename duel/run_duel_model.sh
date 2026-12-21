#!/bin/bash
# On the GPU host: one model's duplicate matches (6max fixed + varied), same seed/opponents as every earlier model.
# usage: ./run_duel_model.sh MODEL DEALS SHARDS   (MODEL: merged3 needs kev4b-merged3 on :8013; kev4b-full on :8011 for the regulars)
M=$1; DEALS=${2:-1500}; SHARDS=${3:-3}; cd /workspace/poker/duel; mkdir -p out; source /venv/main/bin/activate
for T in 6max varied; do
  ST=fixed; [ $T = varied ] && ST=varied
  for k in $(seq 0 $((SHARDS-1))); do
    python duel.py --opponents ${OPP:-reg80,reg80,reg75,reg75,tag} --model $M --stacks $ST --deals $DEALS --shard $k --shards $SHARDS --dir out/$T/$M/s$k >> out/log_${T}_${M}_$k.txt 2>&1 &
  done
done
echo "launched $(date -u +%T): $M deals=$DEALS shards=$SHARDS"; wait; echo "DUEL_DONE $M $(date -u +%T)"
