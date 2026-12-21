#!/bin/bash
# 3-handed Spin & Go post-flop solves on the pod CPUs: jobs -> W parallel solver_cli (T threads each) -> convert3 -> data files. Run in tmux `postflop3`.
# progress3.json reaches stage "done" only after both output files are fully written (merged5_ft waits for it).
set -u; D=/workspace/poker/postflop; cd $D; NTR=${1:-1150}; NTE=${2:-100}; W=${3:-10}; T=${4:-2}
rm -rf out3 chunks3 SOLVES3_DONE; mkdir -p out3 chunks3
echo "{\"stage\": \"build\", \"updated\": $(date +%s)}" > progress3.json
python3 gen_jobs3.py $NTR $NTE $D | tail -2
cat jobs3_test.jsonl jobs3_train.jsonl | python3 -c "
import sys,random; L=sys.stdin.readlines(); random.Random(3).shuffle(L); W=$W
fs=[open(f'chunks3/c_{i}.jsonl','w') for i in range(W)]
[fs[i % W].write(l) for i, l in enumerate(L)]"
T0=$(date +%s); (python3 progress3.py $((NTR+NTE)) $T0 &)
for i in $(seq 0 $((W-1))); do RAYON_NUM_THREADS=$T nice -n 5 ./solver_cli/target/release/solver_cli < chunks3/c_$i.jsonl > out3/res_$i.jsonl 2> out3/err_$i.log & done
wait; touch SOLVES3_DONE; sleep 2; echo "solves done $(date -u +%T)"
echo "{\"stage\": \"converting\", \"jobs_total\": $((NTR+NTE)), \"jobs_done\": $((NTR+NTE)), \"started\": $T0, \"updated\": $(date +%s)}" > progress3.json
python3 convert3.py jobs3_train.jsonl "out3/res_*.jsonl" /workspace/poker/data/spin_postflop_train.jsonl.tmp 5 11
python3 convert3.py jobs3_test.jsonl "out3/res_*.jsonl" /workspace/poker/data/test_spinpostflop_eval.jsonl.tmp 2 12
mv /workspace/poker/data/spin_postflop_train.jsonl.tmp /workspace/poker/data/spin_postflop_train.jsonl
mv /workspace/poker/data/test_spinpostflop_eval.jsonl.tmp /workspace/poker/data/test_spinpostflop_eval.jsonl
cp /workspace/poker/data/test_spinpostflop_eval.jsonl /workspace/poker/data/test_spinpostflop.jsonl
python3 - <<PY
import json, time, glob
tr = sum(1 for _ in open("/workspace/poker/data/spin_postflop_train.jsonl")); te = sum(1 for _ in open("/workspace/poker/data/test_spinpostflop.jsonl"))
errs = sum(l.count('"error"') for f in glob.glob("$D/out3/res_*.jsonl") for l in open(f))
json.dump({"stage": "done", "jobs_total": $((NTR+NTE)), "jobs_done": $((NTR+NTE)), "spots": tr, "test_spots": te, "started": $T0, "eta_epoch": None,
           "sec_per_job": round((time.time() - $T0) / $((NTR+NTE)), 2), "errors": errs, "updated": time.time()}, open("$D/progress3.json.tmp", "w"))
import os; os.replace("$D/progress3.json.tmp", "$D/progress3.json")
print("train", tr, "test", te, "errors", errs)
PY
echo "POSTFLOP3_DONE $(date -u +%T)"
