#!/bin/bash
# kev4b-merged4 on the RTX 5090: a COPY of kev4b-merged3 trained on short-stack post-flop solver spots + heavier replay. Keeps the desk models
# (kev4b-full :8011, kev4b-merged :8012) serving if memory allows; only merged3's match server (:8013) is stopped. Existing runs are only read.
set -u; cd /workspace/poker; ts() { date -u +%FT%TZ; }
source /venv/main/bin/activate
echo "$(ts) STAGE data"
python src/make_merged4_data.py > results/merged4_data.log 2>&1; tail -1 results/merged4_data.log
echo "$(ts) STAGE setup"
for p in $(ps -eo pid,args | grep "[k]ev.serve --run /workspace/poker/runs/kev4b-merged3 " | awk '{print $1}'); do kill $p; done; sleep 8
rm -rf runs/kev4b-merged4-init; mkdir -p runs/kev4b-merged4-init
for f in runs/kev4b-merged3/*; do [ -f "$f" ] && cp -a "$f" runs/kev4b-merged4-init/; done; chmod -R u+w runs/kev4b-merged4-init
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; df -h / | tail -1
cd /workspace/poker/kev
echo "$(ts) STAGE baseline"
python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-merged3 --tag merged4_base --splits postflopshort > /workspace/poker/results/merged4_base.log 2>&1; tail -1 /workspace/poker/results/merged4_base.log
KEV="python -m kev.train --base Qwen/Qwen3.5-4B-Base --base_revision 1001bb4d826a52d1f399e183466143f4da7b741b --init_from /workspace/poker/runs/kev4b-merged4-init --epochs 1 --lr 2e-5 --dtype bf16 --weights_dtype bf16 --device cuda --p_none 0 --p_none_distract 0 --p_distract 0 --seed 47 --data /workspace/poker/data/merged4/train.jsonl --save_every 50000 --eval_data /workspace/poker/data/merged4/val.jsonl --eval_n 2000 --out /workspace/poker/runs/kev4b-merged4"
echo "$(ts) STAGE train"
$KEV --batch 8 --accum 1 --checkpointing 1 > /workspace/poker/runs/kev4b-merged4.log 2>&1
if [ ! -f /workspace/poker/runs/kev4b-merged4/adapter_model.safetensors ]; then
  echo "$(ts) batch 8 with the desk models loaded failed; freeing the GPU and retrying"; tail -5 /workspace/poker/runs/kev4b-merged4.log
  for p in $(ps -eo pid,args | grep "[k]ev.serve" | awk '{print $1}'); do kill $p; done; sleep 8; FREED=1
  rm -rf /workspace/poker/runs/kev4b-merged4; $KEV --batch 8 --accum 1 --checkpointing 1 > /workspace/poker/runs/kev4b-merged4.log 2>&1
fi
if [ -f /workspace/poker/runs/kev4b-merged4/adapter_model.safetensors ]; then
  echo "$(ts) STAGE eval"
  python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-merged4 --tag merged4 --splits postflopshort,seats,rjsizes,rj6,6max,spin,preflopnew,postflopnew > /workspace/poker/results/merged4_eval.log 2>&1; tail -9 /workspace/poker/results/merged4_eval.log
else echo "$(ts) TRAIN_FAILED"; fi
echo "$(ts) STAGE serve"
if [ "${FREED:-0}" = 1 ]; then
  (setsid nohup python -m kev.serve --run /workspace/poker/runs/kev4b-full --port 8011 > /workspace/poker/results/serve_full.log 2>&1 < /dev/null &)
  (setsid nohup python -m kev.serve --run /workspace/poker/runs/kev4b-merged --port 8012 > /workspace/poker/results/serve_merged.log 2>&1 < /dev/null &)
  for port in 8011 8012; do for i in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:$port/v1/models | grep -q kev-latest && { echo "server :$port up"; break; }; sleep 5; done; done
fi
echo "$(ts) MERGED4_DONE"
