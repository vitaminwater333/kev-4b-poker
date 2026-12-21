"""Training mix for kev4b-merged: one stack-aware model for 6-max cash and Spin & Go.
  - PokerBench (6-max, 100 BB): most rewritten to the stack-aware 6-max instruction ("cash game ... effective stack 100 big blinds",
    state.effective_stack_bb = 100), some kept with the original instruction so today's desk prompt keeps working;
  - Spin & Go short-stack chart spots (as in kev4b-spin);
  - 6-max short-stack push/fold spots (charts/make_6max_data.py, <= 12 BB).
Writes data/merged/{merged_train,merged_val}.jsonl and data/merged/test_6max.jsonl.
usage: python src/make_merged_data.py [n_pb_new 90000] [n_pb_old 40000] [n_spin 90000] [n_6max 80000]"""
import json, os, random, subprocess, sys
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(P, "data"); OUT = os.path.join(D, "merged"); os.makedirs(OUT, exist_ok=True)
n_new, n_old, n_spin, n_6 = [int(x) for x in (sys.argv[1:5] + ["90000", "40000", "90000", "80000"][len(sys.argv[1:5]):])]
rng = random.Random(2026)
NEW_INS = "You are playing 6-max No Limit Texas Hold'em (cash game, blinds 0.5/1). The effective stack is 100 big blinds. Choose the game-theory-optimal action for the hero."

def split(path):
    pb, spin = [], []
    for l in open(path):
        r = json.loads(l); (spin if r["questions"]["action"].get("src") == "spin_charts" else pb).append(r)
    return pb, spin

def stack_aware(r):
    r = json.loads(json.dumps(r)); r["questions"]["action"]["instructions"] = NEW_INS; r["state"]["effective_stack_bb"] = 100
    r["questions"]["action"]["src"] = "pokerbench_stack"; return r

def six(n, name, seed):
    path = os.path.join(OUT, name)
    subprocess.run([sys.executable, "make_6max_data.py", str(n), path, str(seed), os.path.join(P, "charts", "vast", "pf_6max.json")], cwd=os.path.join(P, "charts"), check=True)
    return [json.loads(l) for l in open(path)]

pb, spin = split(os.path.join(D, "spin", "spin_mix_train.jsonl")); rng.shuffle(pb); rng.shuffle(spin)
train = [stack_aware(r) for r in pb[:n_new]] + pb[n_new:n_new + n_old] + spin[:n_spin] + six(n_6, "six_train_raw.jsonl", 21)
rng.shuffle(train)
vpb, vspin = split(os.path.join(D, "spin", "spin_mix_val.jsonl"))
val = [stack_aware(r) for r in vpb[:500]] + vpb[500:800] + vspin[:700] + six(600, "six_val_raw.jsonl", 22)
rng.shuffle(val)
test6 = six(2000, "test_6max_eval.jsonl", 23)                       # "eval" in the name: labels are the chart's main play
for name, rows in (("merged_train.jsonl", train), ("merged_val.jsonl", val), ("test_6max.jsonl", test6)):
    with open(os.path.join(OUT, name), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
from collections import Counter
print("train", len(train), dict(Counter(r["questions"]["action"].get("src", "?") for r in train)))
print("val", len(val), dict(Counter(r["questions"]["action"].get("src", "?") for r in val)), "| test_6max", len(test6))
