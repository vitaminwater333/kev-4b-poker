#!/bin/bash
# 6-max push/fold solve on the pod CPUs: one process per stack size (2 threads each), then merge into pf_6max.json.
cd /workspace/poker/charts; mkdir -p pf6
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for S in $(seq 5 25); do python solve_6max_pf.py 300 $S pf6/pf_$S.json > pf6/log_$S.txt 2>&1 & done
wait
python - <<'PY'
import json, glob
out = None
for f in sorted(glob.glob("pf6/pf_*.json"), key=lambda f: float(f.split("_")[-1][:-5])):
    d = json.load(open(f))
    if out is None:
        out = {k: v for k, v in d.items() if k not in ("open", "call", "overcall", "grid")}; out.update({"grid": [], "open": {}, "call": {}, "overcall": {}})
    out["grid"] += d["grid"]
    for k in ("open", "call", "overcall"):
        for node, by in d[k].items(): out[k].setdefault(node, {}).update(by)
json.dump(out, open("pf_6max.json", "w")); print("merged", out["grid"])
PY
echo PF6_DONE
