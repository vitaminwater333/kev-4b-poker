#!/bin/bash
# kev4b-merged2 fine-tune on the Vast 3090: start from a COPY of kev4b-merged (runs/kev4b-merged2-init), train on data/merged2/train.jsonl
# (12-40 BB 6-max raise / re-shove / fold chart spots + replay of kev4b-merged's mix), write runs/kev4b-merged2, test, then put
# kev4b-full (:8011) and kev4b-merged (:8012) back on the desk and resume the paused merged duplicate matches.
# kev4b-full, kev4b-spin and kev4b-merged are only read.
set -u; cd /workspace/poker; ts() { date -u +%FT%TZ; }
source /venv/main/bin/activate
echo "$(ts) STAGE setup"
tmux kill-session -t duel_merged 2>/dev/null
for p in $(ps -eo pid,args | grep -E "[d]uel.py --opponents" | awk '{print $1}'); do kill $p; done
for p in $(ps -eo pid,args | grep "[k]ev.serve" | awk '{print $1}'); do kill $p; done; sleep 8
rm -rf runs/kev4b-merged2-init; mkdir -p runs/kev4b-merged2-init
for f in runs/kev4b-merged/*; do [ -f "$f" ] && cp -a "$f" runs/kev4b-merged2-init/; done; chmod -R u+w runs/kev4b-merged2-init
ls runs/kev4b-merged2-init; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
cd /workspace/poker/kev
echo "$(ts) STAGE baseline"
python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-merged --tag merged_rj6base --splits rj6 > /workspace/poker/results/merged_rj6base.log 2>&1; tail -1 /workspace/poker/results/merged_rj6base.log
python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-full --tag full_rj6base --splits rj6 > /workspace/poker/results/full_rj6base.log 2>&1; tail -1 /workspace/poker/results/full_rj6base.log
KEV="python -m kev.train --base Qwen/Qwen3.5-4B-Base --base_revision 1001bb4d826a52d1f399e183466143f4da7b741b --init_from /workspace/poker/runs/kev4b-merged2-init --epochs 1 --lr 2e-5 --dtype bf16 --weights_dtype bf16 --device cuda --p_none 0 --p_none_distract 0 --p_distract 0 --seed 45 --data /workspace/poker/data/merged2/train.jsonl --save_every 50000 --eval_data /workspace/poker/data/merged2/val.jsonl --eval_n 2000 --out /workspace/poker/runs/kev4b-merged2"
echo "$(ts) STAGE train"
$KEV --batch 8 --accum 1 --checkpointing 1 > /workspace/poker/runs/kev4b-merged2.log 2>&1
if [ ! -f /workspace/poker/runs/kev4b-merged2/adapter_model.safetensors ]; then
  echo "$(ts) batch 8 failed, retrying at batch 4 / accum 2"; tail -5 /workspace/poker/runs/kev4b-merged2.log
  rm -rf /workspace/poker/runs/kev4b-merged2; $KEV --batch 4 --accum 2 --checkpointing 1 > /workspace/poker/runs/kev4b-merged2.log 2>&1
fi
if [ -f /workspace/poker/runs/kev4b-merged2/adapter_model.safetensors ]; then
  echo "$(ts) STAGE eval"
  python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-merged2 --tag merged2 --splits rj6,6max,spin,preflopnew,postflopnew > /workspace/poker/results/merged2_eval.log 2>&1; tail -6 /workspace/poker/results/merged2_eval.log
else echo "$(ts) TRAIN_FAILED"; fi
echo "$(ts) STAGE serve"
(setsid nohup python -m kev.serve --run /workspace/poker/runs/kev4b-full --port 8011 > /workspace/poker/results/serve_full.log 2>&1 < /dev/null &)
(setsid nohup python -m kev.serve --run /workspace/poker/runs/kev4b-merged --port 8012 > /workspace/poker/results/serve_merged.log 2>&1 < /dev/null &)
for port in 8011 8012; do for i in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:$port/v1/models | grep -q kev-latest && { echo "server :$port up"; break; }; sleep 5; done; done
echo "$(ts) STAGE resume_duel"
cd /workspace/poker/duel && tmux new-session -d -s duel_merged "./run_duel_merged.sh 1500 3 2>&1 | tee -a run_duel_merged.log"
echo "$(ts) MERGED2_DONE"
