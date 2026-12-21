"""Writes /workspace/poker/postflop/progress.json every 30 s while the solves run (read by the dashboard)."""
import glob, json, os, sys, time
D = "/workspace/poker/postflop"; total = int(sys.argv[1]); t0 = float(sys.argv[2]); SPJ = 58               # ~58 training spots per solved flop (5 hands per node, half the pure folds dropped)
def write(stage, done, errs, spots, eta, spj):
    json.dump({"stage": stage, "jobs_total": total, "jobs_done": done, "spots": spots, "started": t0, "eta_epoch": eta, "sec_per_job": spj, "errors": errs,
               "updated": time.time()}, open(D + "/progress.json.tmp", "w")); os.replace(D + "/progress.json.tmp", D + "/progress.json")
while not os.path.exists(D + "/SOLVES_DONE"):
    done = errs = 0
    for f in glob.glob(D + "/out/res_*.jsonl"):
        for l in open(f):
            done += 1; errs += '"error"' in l[:200]
    el = time.time() - t0; spj = el / done if done else None
    write("solving", done, errs, done * SPJ, time.time() + (total - done) * spj if spj else None, round(spj, 2) if spj else None); time.sleep(30)
