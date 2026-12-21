#!/bin/bash
# kev4b-merged3, started by itself once the per-seat charts, kev4b-merged2 and the kev4b-merged matches are all finished.
# Starts from a COPY of kev4b-merged2 if its tests passed (12-40 BB up at least 1 point, PokerBench not down more than 1.5), else of kev4b-merged.
# Trains on per-seat-stack spots + every open size + replay, tests, then serves kev4b-full (:8011) and kev4b-merged (:8012) again.
# Nothing on the desk changes: kev4b-merged3 is only used once approved. Existing runs are only read.
set -u; cd /workspace/poker; ts() { date -u +%FT%TZ; }
source /venv/main/bin/activate
echo "$(ts) STAGE waiting"
until grep -q SEATS_ALL_DONE charts/run_seats.log 2>/dev/null && grep -q MERGED2_DONE results/merged2_orchestrator.log 2>/dev/null && grep -q MERGED_DUEL_DONE duel/run_duel_merged.log 2>/dev/null; do sleep 60; done
echo "$(ts) STAGE data"
python src/make_merged3_data.py > results/merged3_data.log 2>&1; tail -1 results/merged3_data.log
INIT=$(python - <<'PY'
import json
def g(p, k):
    try: return json.load(open(p))[k]["exact_match"] * 100
    except Exception: return None
r = "/workspace/poker/results/"
new = g(r + "merged2_summary.json", "rj6"); base = g(r + "merged_rj6base_summary.json", "rj6")
pre = g(r + "merged2_summary.json", "preflopnew"); post = g(r + "merged2_summary.json", "postflopnew")
ok = None not in (new, base, pre, post) and new >= base + 1 and pre >= 91.8 - 1.5 and post >= 87.8 - 1.5
print("kev4b-merged2" if ok else "kev4b-merged")
PY
)
echo "$(ts) init from $INIT"
echo "$(ts) STAGE setup"
for p in $(ps -eo pid,args | grep "[k]ev.serve" | awk '{print $1}'); do kill $p; done; sleep 8
rm -rf runs/kev4b-merged3-init; mkdir -p runs/kev4b-merged3-init
for f in runs/$INIT/*; do [ -f "$f" ] && cp -a "$f" runs/kev4b-merged3-init/; done; chmod -R u+w runs/kev4b-merged3-init
rm -rf runs/kev4b-merged2/ckpt-* 2>/dev/null                                   # disk: kev4b-merged2's final weights stay, its mid-run checkpoints go
cd /workspace/poker/kev
echo "$(ts) STAGE baseline"
python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/$INIT --tag merged3_base --splits seats,rjsizes > /workspace/poker/results/merged3_base.log 2>&1; tail -2 /workspace/poker/results/merged3_base.log
KEV="python -m kev.train --base Qwen/Qwen3.5-4B-Base --base_revision 1001bb4d826a52d1f399e183466143f4da7b741b --init_from /workspace/poker/runs/kev4b-merged3-init --epochs 1 --lr 2e-5 --dtype bf16 --weights_dtype bf16 --device cuda --p_none 0 --p_none_distract 0 --p_distract 0 --seed 46 --data /workspace/poker/data/merged3/train.jsonl --save_every 50000 --eval_data /workspace/poker/data/merged3/val.jsonl --eval_n 2000 --out /workspace/poker/runs/kev4b-merged3"
echo "$(ts) STAGE train"
$KEV --batch 8 --accum 1 --checkpointing 1 > /workspace/poker/runs/kev4b-merged3.log 2>&1
if [ ! -f /workspace/poker/runs/kev4b-merged3/adapter_model.safetensors ]; then
  echo "$(ts) batch 8 failed, retrying at batch 4 / accum 2"; tail -5 /workspace/poker/runs/kev4b-merged3.log
  rm -rf /workspace/poker/runs/kev4b-merged3; $KEV --batch 4 --accum 2 --checkpointing 1 > /workspace/poker/runs/kev4b-merged3.log 2>&1
fi
if [ -f /workspace/poker/runs/kev4b-merged3/adapter_model.safetensors ]; then
  echo "$(ts) STAGE eval"
  python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-merged3 --tag merged3 --splits seats,rjsizes,rj6,6max,spin,preflopnew,postflopnew > /workspace/poker/results/merged3_eval.log 2>&1; tail -8 /workspace/poker/results/merged3_eval.log
else echo "$(ts) TRAIN_FAILED"; fi
echo "$(ts) STAGE serve"
(setsid nohup python -m kev.serve --run /workspace/poker/runs/kev4b-full --port 8011 > /workspace/poker/results/serve_full.log 2>&1 < /dev/null &)
(setsid nohup python -m kev.serve --run /workspace/poker/runs/kev4b-merged --port 8012 > /workspace/poker/results/serve_merged.log 2>&1 < /dev/null &)
for port in 8011 8012; do for i in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:$port/v1/models | grep -q kev-latest && { echo "server :$port up"; break; }; sleep 5; done; done
echo "$(ts) MERGED3_DONE"
