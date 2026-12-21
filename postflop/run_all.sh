#!/bin/bash
# Post-flop solver pipeline on the pod CPUs: jobs -> 19 parallel solver_cli (8 threads each) -> convert -> data files. Run in tmux `postflop`.
set -u; D=/workspace/poker/postflop; cd $D; NTR=${1:-4500}; NTE=${2:-300}; W=${3:-19}; T=${4:-8}
rm -rf out chunks SOLVES_DONE; mkdir -p out chunks
echo "{\"stage\": \"build\", \"updated\": $(date +%s)}" > progress.json
python3 gen_jobs.py $NTR $NTE $D | tail -2
cat jobs_test.jsonl jobs_train.jsonl | python3 -c "
import sys,random; L=sys.stdin.readlines(); random.Random(1).shuffle(L); W=$W
fs=[open(f'chunks/c_{i}.jsonl','w') for i in range(W)]
[fs[i % W].write(l) for i, l in enumerate(L)]"
T0=$(date +%s); (python3 progress.py $((NTR+NTE)) $T0 &) 
for i in $(seq 0 $((W-1))); do RAYON_NUM_THREADS=$T nice -n 5 ./solver_cli/target/release/solver_cli < chunks/c_$i.jsonl > out/res_$i.jsonl 2> out/err_$i.log & done
wait; touch SOLVES_DONE; echo "solves done $(date -u +%T)"
echo "{\"stage\": \"converting\", \"jobs_total\": $((NTR+NTE)), \"jobs_done\": $((NTR+NTE)), \"started\": $T0, \"updated\": $(date +%s)}" > progress.json
python3 convert.py jobs_train.jsonl "out/res_*.jsonl" /workspace/poker/data/postflop_train.jsonl 5 11
python3 convert.py jobs_test.jsonl "out/res_*.jsonl" /workspace/poker/data/test_postflopshort_eval.jsonl 2 12
cp /workspace/poker/data/test_postflopshort_eval.jsonl /workspace/poker/data/test_postflopshort.jsonl
python3 - <<PY
import json, time
tr = sum(1 for _ in open("/workspace/poker/data/postflop_train.jsonl")); te = sum(1 for _ in open("/workspace/poker/data/test_postflopshort.jsonl"))
errs = sum(l.count('"error"') for f in __import__("glob").glob("$D/out/res_*.jsonl") for l in open(f))
json.dump({"stage": "done", "jobs_total": $((NTR+NTE)), "jobs_done": $((NTR+NTE)), "spots": tr, "test_spots": te, "started": $T0, "eta_epoch": None, "sec_per_job": round((time.time() - $T0) / $((NTR+NTE)), 2),
           "errors": errs, "updated": time.time()}, open("$D/progress.json", "w"))
print("train", tr, "test", te, "errors", errs)
PY
echo "POSTFLOP_DONE $(date -u +%T)"
