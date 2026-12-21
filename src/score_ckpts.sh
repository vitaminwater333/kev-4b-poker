#!/bin/bash
# Wait for the half run to finish, then score every saved checkpoint (and the final model) on the validation sample, per street, on the GPU.
cd /workspace/poker; export PATH=$HOME/.local/bin:$PATH
while ! grep -q HALF_DONE results/orchestrator.log; do sleep 30; done
echo "$(date -u +%FT%TZ) CKPT_SCORING start" >> results/orchestrator.log
for d in $(ls -d runs/kev4b-half/ckpt-* | sort -t- -k2 -n); do
  n=$(basename $d | sed 's/ckpt-//'); [ -f results/ckpt/ckpt-$n.json ] && continue
  (cd kev && uv run python /workspace/poker/src/eval_ckpt_gpu.py --ckpt /workspace/poker/$d --n 2000) > results/ckpt_eval_$n.log 2>&1
done
# final model (end of half) as ckpt-275020
cp -r runs/kev4b-half runs/kev4b-half-final 2>/dev/null; rm -rf runs/kev4b-half-final/ckpt-*
(cd kev && uv run python /workspace/poker/src/eval_ckpt_gpu.py --ckpt /workspace/poker/runs/kev4b-half-final --n 2000) > results/ckpt_eval_final.log 2>&1
python3 - <<'PY'
import json,glob,os
p="/workspace/poker/results/ckpt/ckpt-final.json"
if os.path.exists("/workspace/poker/results/ckpt_eval_final.log"):
    for f in glob.glob("/workspace/poker/results/ckpt/ckpt-*.json"):
        d=json.load(open(f))
        if d.get("ckpt","").endswith("kev4b-half-final"): d["records_seen"]=275020; json.dump(d,open("/workspace/poker/results/ckpt/ckpt-275020.json","w"),indent=1); os.remove(f) if f!="/workspace/poker/results/ckpt/ckpt-275020.json" else None
PY
echo "$(date -u +%FT%TZ) CKPT_DONE" >> results/orchestrator.log
