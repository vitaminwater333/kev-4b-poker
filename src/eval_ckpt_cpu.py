"""Score a saved checkpoint on the validation sample using the CPU (GPU is busy training). Per-street breakdown.
usage: uv run python eval_ckpt_cpu.py --ckpt runs/kev4b-half/ckpt-50000 --n 2000"""
import argparse, json, time, statistics, sys, re, os, torch
sys.path.insert(0, "/workspace/poker/kev")
def atype(s):
    s = s.lower()
    if s.startswith(("fold", "check", "call")): return s.split()[0]
    if s.startswith("allin") or re.match(r"[\d.]+bb", s) or s.startswith("raise"): return "raise"
    return "bet" if s.startswith("bet") else s
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--n", type=int, default=2000); a = ap.parse_args()
torch.set_num_threads(max(8, os.cpu_count() // 2))
from kev.predictors import LocalPredictor
pred = LocalPredictor(a.ckpt, "cpu")
recs = [json.loads(l) for l in open("/workspace/poker/data/val_2k.jsonl")][:a.n]
rows = []; t0 = time.time()
for i, r in enumerate(recs):
    q = r["questions"]["action"]; p = pred(r)["probabilities"]["action"]; c = max(p, key=p.get)
    rows.append({"split": "preflop" if r["state"]["street"] == "preflop" else "postflop", "street": r["state"]["street"], "exact": c == q["label"], "action": atype(c) == atype(q["label"])})
    if (i + 1) % 200 == 0: print(i + 1, f"{time.time()-t0:.0f}s", flush=True)
out = {"ckpt": a.ckpt, "records_seen": int(re.search(r"ckpt-(\d+)", a.ckpt)[1]), "n": len(rows), "device": "cpu"}
for split in ("preflop", "postflop"):
    v = [x for x in rows if x["split"] == split]
    if v: out[split] = {"n": len(v), "exact": statistics.mean(x["exact"] for x in v), "action": statistics.mean(x["action"] for x in v)}
streets = {}
for x in rows: streets.setdefault(x["street"], []).append(x)
out["by_street"] = {k: {"n": len(v), "exact": statistics.mean(x["exact"] for x in v)} for k, v in sorted(streets.items())}
os.makedirs("/workspace/poker/results/ckpt", exist_ok=True)
json.dump(out, open(f"/workspace/poker/results/ckpt/ckpt-{out['records_seen']}.json", "w"), indent=1); print(json.dumps(out))
