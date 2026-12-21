"""(On the pod) training mix for kev4b-merged4 = a copy of kev4b-merged3 + short-stack post-flop solver spots + heavier replay (to stop the drift on
PokerBench post-flop and Spin & Go). Writes data/merged4/{train,val}.jsonl.
usage: cd /workspace/poker && python src/make_merged4_data.py [postflop file] [n_m3_replay 40000] [n_pb_post 30000] [n_spin 10000]"""
import json, os, random, sys
R = "/workspace/poker"; OUT = f"{R}/data/merged4"; os.makedirs(OUT, exist_ok=True)
PF = sys.argv[1] if len(sys.argv) > 1 else f"{R}/data/postflop_train_p1.jsonl"
n_m3, n_pb, n_spin = [int(x) for x in (sys.argv[2:5] + ["40000", "30000", "10000"][len(sys.argv[2:5]):])]
rng = random.Random(2029)
def rows(p): return [json.loads(l) for l in open(p)]
pf = rows(PF); rng.shuffle(pf); pf_val, pf = pf[:600], pf[600:]
m3 = rows(f"{R}/data/merged3/train.jsonl"); rng.shuffle(m3)
mt = rows(f"{R}/data/merged_train.jsonl"); rng.shuffle(mt)
pb_post = [r for r in mt if r["state"].get("street") not in (None, "preflop") and r["questions"]["action"].get("src", "").startswith("pokerbench")]
spin = [r for r in mt if r["questions"]["action"].get("src") == "spin_charts"]
train = pf + m3[:n_m3] + pb_post[:n_pb] + spin[:n_spin]; rng.shuffle(train)
mv = rows(f"{R}/data/merged3/val.jsonl"); rng.shuffle(mv)
val = pf_val + mv[:1400]; rng.shuffle(val)
for p, rs in ((f"{OUT}/train.jsonl", train), (f"{OUT}/val.jsonl", val)):
    with open(p, "w") as f:
        for r in rs: f.write(json.dumps(r) + "\n")
from collections import Counter
print("train", len(train), dict(Counter(r["questions"]["action"].get("src", "?") for r in train)), "| val", len(val), "| pb post-flop available", len(pb_post), "| spin", len(spin))
