"""Training mix for kev4b-merged2 (a copy of kev4b-merged, fine-tuned further): 6-max 12-40 BB raise / re-shove / fold chart spots
(charts/make_rj6_data.py) + a replay of kev4b-merged's own training mix so it keeps what it knows.
Writes data/merged2/{train,val}.jsonl and data/test_rj6.jsonl (chart's main play as the label).
usage: python src/make_merged2_data.py [n_rj6 80000] [n_replay 50000]"""
import json, os, random, subprocess, sys
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(P, "data"); OUT = os.path.join(D, "merged2"); os.makedirs(OUT, exist_ok=True)
n_rj, n_rep = [int(x) for x in (sys.argv[1:3] + ["80000", "50000"][len(sys.argv[1:3]):])]
rng = random.Random(2027)

def rj(n, path, seed):
    subprocess.run([sys.executable, "make_rj6_data.py", str(n), path, str(seed), os.path.join(P, "charts", "rj_6max.json")], cwd=os.path.join(P, "charts"), check=True)
    return [json.loads(l) for l in open(path)]

def sample(path, n):
    rows = [l for l in open(path)]; rng.shuffle(rows); return [json.loads(l) for l in rows[:n]]

train = rj(n_rj, os.path.join(OUT, "rj6_train_raw.jsonl"), 41) + sample(os.path.join(D, "merged", "merged_train.jsonl"), n_rep); rng.shuffle(train)
val = rj(600, os.path.join(OUT, "rj6_val_raw.jsonl"), 42) + sample(os.path.join(D, "merged", "merged_val.jsonl"), 1400); rng.shuffle(val)
test = rj(2000, os.path.join(OUT, "rj6_test_eval.jsonl"), 43)
for path, rows in ((os.path.join(OUT, "train.jsonl"), train), (os.path.join(OUT, "val.jsonl"), val), (os.path.join(D, "test_rj6.jsonl"), test)):
    with open(path, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
from collections import Counter
print("train", len(train), dict(Counter(r["questions"]["action"].get("src", "?") for r in train)), "| val", len(val), "| test_rj6", len(test))
