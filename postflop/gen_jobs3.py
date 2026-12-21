"""3-handed Spin & Go single-raised-pot post-flop solver jobs from charts/rj_3h.json (min-raise to 2bb pots).
(a) BTN raises to 2bb, SB folds, BB calls: BTN in position, SB blind dead (pot 4.5). (b) BTN folds, SB raises to 2bb, BB calls: SB out of position (pot 4).
Ranges = chart raise / call frequencies per hand class. Chip unit = 0.1 BB. usage: python gen_jobs3.py N_TRAIN N_TEST OUT_DIR"""
import json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "charts"))
from hands import CLASSES
N_TR, N_TE, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
CH = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "charts", "rj_3h.json")))["nodes"]
RANKS = "23456789TJQKA"; SUITS = "cdhs"
def rng_str(w): return ",".join(f"{c}:{x:.3f}" if x < 0.999 else c for c, x in zip(CLASSES, w) if x >= 0.005)
def scenarios():
    out = []
    for k in CH["btn_open"]["by_stack"]:
        S = float(k)
        for P, on, cn in (("BTN", "btn_open", "bb_vs_btn_raise"), ("SB", "sb_open", "bb_vs_sb_raise")):
            op = [r[1] for r in CH[on]["by_stack"][k]]; ca = [r[1] for r in CH[cn]["by_stack"][k]]
            if sum(op) < 1 or sum(ca) < 1: continue                           # under ~1 hand class: not a real spot
            oop, ip = ("BB", "BTN") if P == "BTN" else ("SB", "BB")
            out.append({"S": S, "opener": P, "caller": "BB", "oop": oop, "ip": ip, "pot_bb": 4.5 if P == "BTN" else 4.0, "eff_bb": S - 2,
                        "oop_range": rng_str(op if oop == P else ca), "ip_range": rng_str(op if ip == P else ca)})
    return out
def flop(r): d = [a + b for a in RANKS for b in SUITS]; return "".join(r.sample(d, 3))
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); sc = scenarios(); r = random.Random(17)
    print(len(sc), "scenarios; stacks", sorted({s["S"] for s in sc})[:4], "...", "openers", sorted({s["opener"] for s in sc}))
    for name, n, base in (("train", N_TR, 2 * 10 ** 6), ("test", N_TE, 3 * 10 ** 6)):
        with open(os.path.join(OUT, f"jobs3_{name}.jsonl"), "w") as f:
            for i in range(n):
                s = r.choice(sc); j = dict(s); j.update(id=base + i, split=name, flop=flop(r), pot=round(10 * s["pot_bb"]), eff_stack=round(10 * s["eff_bb"]), seed=base + i + 1)
                f.write(json.dumps(j) + "\n")
    print("wrote", N_TR, N_TE)
