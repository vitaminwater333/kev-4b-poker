"""(On the pod) training mix for kev4b-merged3: per-seat-stack spots (charts/seats_train.jsonl), 12-40 BB spots for every open size
(2 / 2.5 / 3 / 4 BB, equal stacks) and a replay of kev4b-merged's mix. Writes data/merged3/{train,val}.jsonl, data/test_seats.jsonl, data/test_rjsizes.jsonl.
usage: cd /workspace/poker && python src/make_merged3_data.py [n_seats 70000] [n_per_size 10000] [n_replay 40000]"""
import json, os, random, subprocess, sys
R = "/workspace/poker"; C = f"{R}/charts"; OUT = f"{R}/data/merged3"; os.makedirs(OUT, exist_ok=True)
n_seats, n_size, n_rep = [int(x) for x in (sys.argv[1:4] + ["70000", "10000", "40000"][len(sys.argv[1:4]):])]
rng = random.Random(2028)
def rows(p): return [json.loads(l) for l in open(p)]
def rj(n, chart, path, seed):
    subprocess.run([sys.executable, "make_rj6_data.py", str(n), path, str(seed), f"{C}/{chart}"], cwd=C, check=True); return rows(path)
SIZES = [("rj_6max_r2.0.json", 2.0), ("rj_6max.json", 2.5), ("rj_6max_r3.0.json", 3.0), ("rj_6max_r4.0.json", 4.0)]
seats = rows(f"{C}/seats_train.jsonl"); rng.shuffle(seats)
se = rows(f"{C}/seats_test_eval.jsonl"); rng.shuffle(se)
sizes = []; sval = []; stest = []
for i, (ch, r) in enumerate(SIZES):
    sizes += rj(n_size, ch, f"{OUT}/size{r}_train.jsonl", 60 + i); sval += rj(100, ch, f"{OUT}/size{r}_val.jsonl", 70 + i); stest += rj(500, ch, f"{OUT}/size{r}_test_eval.jsonl", 80 + i)
rep = rows(f"{R}/data/merged_train.jsonl"); rng.shuffle(rep)
train = seats[:n_seats] + sizes + rep[:n_rep]; rng.shuffle(train)
mv = rows(f"{R}/data/merged_val.jsonl"); rng.shuffle(mv)
val = se[:600] + sval + mv[:1000]; rng.shuffle(val)
for p, rs in ((f"{OUT}/train.jsonl", train), (f"{OUT}/val.jsonl", val), (f"{R}/data/test_seats.jsonl", se[600:]), (f"{R}/data/test_rjsizes.jsonl", stest)):
    with open(p, "w") as f:
        for r in rs: f.write(json.dumps(r) + "\n")
from collections import Counter
print("train", len(train), dict(Counter(r["questions"]["action"].get("src", "?") for r in train)), "| val", len(val), "| test_seats", len(se) - 600, "| test_rjsizes", len(stest))
