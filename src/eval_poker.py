"""Evaluate a Kev checkpoint on the fixed PokerBench test sets. Metrics per the PokerBench paper:
exact match (chosen option == solver decision) and action accuracy (action type matches: fold/check/call/bet/raise).
usage (inside the Kev repo, or with KEV_DIR=/path/to/kev):
  uv run python /path/to/kev-4b-poker/src/eval_poker.py --run vitaminwater333/kev-4b-poker --tag merged4 --splits 6max,spin,rj6 [--n N] [--device cuda]
Splits read <data_dir>/test_<split>.jsonl. This repo ships 6max, spin, rj6 and postflopshort; build preflop/postflop (PokerBench) with make_poker.py.
"""
import argparse, json, time, statistics, os, sys, re, subprocess, platform
HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("KEV_DIR"): sys.path.insert(0, os.environ["KEV_DIR"])
def atype(s):
    s = s.lower()
    if s.startswith(("fold", "check", "call")): return s.split()[0]
    if s.startswith("allin") or re.match(r"[\d.]+bb", s) or s.startswith("raise"): return "raise"
    if s.startswith("bet"): return "bet"
    return s
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--data_dir", default=os.path.join(HERE, "..", "data")); ap.add_argument("--device", default="cuda"); ap.add_argument("--splits", default="preflop,postflop"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from kev.predictors import LocalPredictor
    pred = LocalPredictor(a.run, a.device)
    try: gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError: gpu = "none"
    summary = {"run": a.run, "tag": a.tag, "gpu": gpu}
    for split in a.splits.split(","):
        recs = [json.loads(l) for l in open(os.path.join(a.data_dir, f"test_{split}.jsonl"))]; recs = recs[:a.n] if a.n else recs
        rows = []; t0 = time.time()
        for r in recs:
            q = r["questions"]["action"]; lab = q["label"]
            t1 = time.perf_counter(); p = pred(r)["probabilities"]["action"]; dt = (time.perf_counter() - t1) * 1000
            choice = max(p, key=p.get)
            rows.append({"choice": choice, "label": lab, "exact": choice == lab, "action": atype(choice) == atype(lab), "street": r["state"]["street"], "n_opt": len(p), "p": round(p[choice], 4), "ms": dt})
        with open(f"{a.out}/{a.tag}_{split}_predictions.jsonl", "w") as f:
            for x in rows: f.write(json.dumps(x) + "\n")
        by_street = {}
        for x in rows: by_street.setdefault(x["street"], []).append(x)
        lat = sorted(x["ms"] for x in rows)
        summary[split] = {"n": len(rows), "exact_match": statistics.mean(x["exact"] for x in rows), "action_accuracy": statistics.mean(x["action"] for x in rows),
                          "by_street": {k: {"n": len(v), "exact": statistics.mean(x["exact"] for x in v), "action": statistics.mean(x["action"] for x in v)} for k, v in sorted(by_street.items())},
                          "latency_ms_median": lat[len(lat)//2], "latency_ms_p95": lat[int(len(lat)*0.95)], "wall_s": time.time() - t0}
        print(split, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary[split].items() if k != "by_street"}, flush=True)
    json.dump(summary, open(f"{a.out}/{a.tag}_summary.json", "w"), indent=1); print("saved", f"{a.out}/{a.tag}_summary.json")
