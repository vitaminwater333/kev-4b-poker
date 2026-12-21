"""Single-raised-pot post-flop solver jobs from our 12-40 BB pre-flop charts (charts/rj_6max.json, 2.5 BB opens).
Each job: opener P raises to 2.5, caller Q calls, everyone else folds; ranges are the charts' raise / call frequencies per hand class.
Chip unit = 0.1 BB. usage: python gen_jobs.py N_TRAIN N_TEST OUT_DIR [charts]"""
import json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "charts"))
from hands import CLASSES
N_TR, N_TE, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
CH = json.load(open(sys.argv[4] if len(sys.argv) > 4 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "charts", "rj_6max.json")))
POS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]; POST = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]; BLIND = {"SB": 0.5, "BB": 1.0}; R = CH.get("raise_to", 2.5)
PAIRS = [(p, "BB") for p in ("UTG", "HJ", "CO", "BTN", "SB")] + [("BTN", "SB"), ("CO", "SB"), ("CO", "BTN"), ("HJ", "BTN"), ("HJ", "CO")]
RANKS = "23456789TJQKA"; SUITS = "cdhs"

def rng_str(w):
    return ",".join(f"{c}:{x:.3f}" if x < 0.999 else c for c, x in zip(CLASSES, w) if x >= 0.005)

def scenarios():
    out = []
    for S in CH["grid"]:
        k = str(S)
        for P, Q in PAIRS:
            node = f"{Q}_vs_{P}"
            if node not in CH["vs_raise"] or k not in CH["vs_raise"][node]: continue
            op = [r[1] for r in CH["open"][P][k]]; ca = [r[1] for r in CH["vs_raise"][node][k]]
            if sum(op) < 1 or sum(ca) < 1: continue                         # (under ~1 hand class) not a real spot
            oop, ip = (P, Q) if POST.index(P) < POST.index(Q) else (Q, P)
            dead = sum(v for b, v in BLIND.items() if b not in (P, Q))
            out.append({"S": S, "opener": P, "caller": Q, "oop": oop, "ip": ip, "pot_bb": 2 * R + dead, "eff_bb": S - R,
                        "oop_range": rng_str(op if oop == P else ca), "ip_range": rng_str(op if ip == P else ca)})
    return out

def flop(r):
    d = [a + b for a in RANKS for b in SUITS]; c = r.sample(d, 3); return "".join(c)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); sc = scenarios(); r = random.Random(7)
    print(len(sc), "scenarios", sorted({(s["opener"], s["caller"]) for s in sc}))
    for name, n, base in (("train", N_TR, 0), ("test", N_TE, 10 ** 6)):
        with open(os.path.join(OUT, f"jobs_{name}.jsonl"), "w") as f:
            for i in range(n):
                s = r.choice(sc); j = dict(s); j.update(id=base + i, split=name, flop=flop(r), pot=round(10 * s["pot_bb"]), eff_stack=round(10 * s["eff_bb"]), seed=base + i + 1)
                f.write(json.dumps(j) + "\n")
    print("wrote", N_TR, N_TE)
