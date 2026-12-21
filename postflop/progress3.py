"""Writes /workspace/poker/postflop/progress3.json every 30 s while the 3-handed Spin solves run (read by the dashboards)."""
import glob, json, os, sys, time
D = "/workspace/poker/postflop"; total = int(sys.argv[1]); t0 = float(sys.argv[2]); SPJ = 69               # ~69 training spots per solved flop (measured on 20 solves)
while not os.path.exists(D + "/SOLVES3_DONE"):
    done = errs = 0
    for f in glob.glob(D + "/out3/res_*.jsonl"):
        for l in open(f): done += 1; errs += '"error"' in l[:200]
    el = time.time() - t0; spj = el / done if done else None
    json.dump({"stage": "solving", "jobs_total": total, "jobs_done": done, "spots": done * SPJ, "started": t0, "eta_epoch": time.time() + (total - done) * spj if spj else None,
               "sec_per_job": round(spj, 2) if spj else None, "errors": errs, "updated": time.time()}, open(D + "/progress3.json.tmp", "w"))
    os.replace(D + "/progress3.json.tmp", D + "/progress3.json"); time.sleep(30)
