#!/bin/bash
# kev4b-merged fine-tune on the Vast 3090: start from a COPY of kev4b-spin (runs/kev4b-merged-init), train on data/merged_train.jsonl
# (stack-aware PokerBench + Spin & Go charts + 6-max push/fold), write runs/kev4b-merged, evaluate old and new, then serve the originals again.
# The original checkpoints (runs/kev4b-full, runs/kev4b-spin) are only read.
set -u; cd /workspace/poker; ts() { date -u +%FT%TZ; }
source /venv/main/bin/activate
echo "$(ts) STAGE setup"
cd kev && python3 /workspace/poker/src/patch_kev_train.py kev/train.py; cd /workspace/poker
for p in $(ps -eo pid,args | grep "[k]ev.serve" | awk '{print $1}'); do kill $p; done; sleep 5          # free the GPU (the desk is offline while training)
rm -rf runs/kev4b-merged-init; cp -a runs/kev4b-spin runs/kev4b-merged-init; chmod -R u+w runs/kev4b-merged-init
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
cd /workspace/poker/kev
echo "$(ts) STAGE baseline"
python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-spin --tag spin_base --splits 6max > /workspace/poker/results/spin_base.log 2>&1; tail -1 /workspace/poker/results/spin_base.log
python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-full --tag full_base --splits 6max > /workspace/poker/results/full_base.log 2>&1; tail -1 /workspace/poker/results/full_base.log
KEV="python -m kev.train --base Qwen/Qwen3.5-4B-Base --base_revision 1001bb4d826a52d1f399e183466143f4da7b741b --init_from /workspace/poker/runs/kev4b-merged-init --epochs 1 --lr 2e-5 --dtype bf16 --weights_dtype bf16 --device cuda --p_none 0 --p_none_distract 0 --p_distract 0 --seed 44 --data /workspace/poker/data/merged_train.jsonl --save_every 50000 --eval_data /workspace/poker/data/merged_val.jsonl --eval_n 2000 --out /workspace/poker/runs/kev4b-merged"
echo "$(ts) STAGE train"
$KEV --batch 8 --accum 1 --checkpointing 1 > /workspace/poker/runs/kev4b-merged.log 2>&1
if [ ! -f /workspace/poker/runs/kev4b-merged/adapter_model.safetensors ]; then
  echo "$(ts) batch 8 failed, retrying at batch 4 / accum 2"; tail -5 /workspace/poker/runs/kev4b-merged.log
  rm -rf /workspace/poker/runs/kev4b-merged; $KEV --batch 4 --accum 2 --checkpointing 1 > /workspace/poker/runs/kev4b-merged.log 2>&1
fi
[ -f /workspace/poker/runs/kev4b-merged/adapter_model.safetensors ] || { echo "$(ts) TRAIN_FAILED"; exit 1; }
echo "$(ts) STAGE eval"
python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-merged --tag merged --splits 6max,spin,preflop,postflop > /workspace/poker/results/merged_eval.log 2>&1; tail -5 /workspace/poker/results/merged_eval.log
echo "$(ts) STAGE serve"
cd /workspace/poker/kev
(setsid nohup python -m kev.serve --run /workspace/poker/runs/kev4b-full --port 8011 > /workspace/poker/results/serve_full.log 2>&1 < /dev/null &)
(setsid nohup python -m kev.serve --run /workspace/poker/runs/kev4b-spin --port 8009 > /workspace/poker/results/serve_spin.log 2>&1 < /dev/null &)
echo "$(ts) MERGED_DONE"
