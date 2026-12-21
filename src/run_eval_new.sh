#!/bin/bash
# Re-test on PokerBench with the stack-aware instruction: free the GPU (stop both servers), evaluate kev4b-merged / kev4b-spin / kev4b-full
# on preflopnew (+ merged on postflopnew), then serve kev4b-full (:8011) and kev4b-merged (:8012).
set -u; cd /workspace/poker; source /venv/main/bin/activate; ts() { date -u +%FT%TZ; }
echo "$(ts) STAGE stop_servers"; for p in $(ps -eo pid,args | grep "[k]ev.serve" | awk '{print $1}'); do kill $p; done; sleep 8
cd kev
echo "$(ts) STAGE eval_merged"; python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-merged --tag merged_new --splits preflopnew,postflopnew > /workspace/poker/results/merged_new.log 2>&1; tail -3 /workspace/poker/results/merged_new.log
echo "$(ts) STAGE eval_spin"; python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-spin --tag spin_new --splits preflopnew > /workspace/poker/results/spin_new.log 2>&1; tail -2 /workspace/poker/results/spin_new.log
echo "$(ts) STAGE eval_full"; python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-full --tag full_new --splits preflopnew > /workspace/poker/results/full_new.log 2>&1; tail -2 /workspace/poker/results/full_new.log
echo "$(ts) STAGE serve"
(setsid nohup python -m kev.serve --run /workspace/poker/runs/kev4b-full --port 8011 > /workspace/poker/results/serve_full.log 2>&1 < /dev/null &)
(setsid nohup python -m kev.serve --run /workspace/poker/runs/kev4b-merged --port 8012 > /workspace/poker/results/serve_merged.log 2>&1 < /dev/null &)
for port in 8011 8012; do for i in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:$port/v1/models | grep -q kev-latest && { echo "server :$port up"; break; }; sleep 5; done; done
echo "$(ts) EVAL_NEW_DONE"
