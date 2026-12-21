"""6-max cash 12-40 BB pre-flop training spots from the raise / re-shove / fold charts (rj_6max.json), in PokerBench/Kev format.
Spots (menus as the desk gives kev4b-merged at 12-40 BB effective):
  open            first in from UTG/HJ/CO/BTN/SB: fold / 2.5bb / allin
  vs_raise        facing a 2.5 BB open: fold / call / allin
  vs_shove        facing a first-in all-in: fold / call
  opener_reshove  opened to 2.5 BB, facing a re-shove: fold / call (hands drawn from the opener's raising range)
Hand drawn by combos (training: half by combos, half uniform over the 169 classes, and half of the pure folds dropped); label sampled from the chart's mixed strategy (eval sets, "eval" in the file name: the chart's main play).
usage: python make_rj6_data.py N OUT.jsonl [seed] [charts json]"""
import json, random, sys, numpy as np
from hands import CLASSES, COMBOS
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 31)
N_OUT = int(sys.argv[1]); OUT = sys.argv[2]; CH = json.load(open(sys.argv[4] if len(sys.argv) > 4 else "rj_6max.json"))
C2 = np.load("equity2.npz")["C"]; comb = C2.sum(1) / C2.sum()
POS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]; BLIND = {"SB": 0.5, "BB": 1.0}; RAISE = CH.get("raise_to", 2.5)
EVAL = "eval" in OUT

def instr(S):
    return (f"You are playing 6-max No Limit Texas Hold'em (cash game, blinds 0.5/1). The effective stack is {S:g} big blinds. "
            f"Choose the game-theory-optimal action for the hero.")

def folds(a, b):
    return [f"{q} folds" for q in POS[a:b]]

def sample():
    S0 = rng.choice(CH["grid"]); S = round(S0 + rng.uniform(-0.3, 0.3), 1); key = str(S0)
    kind = rng.choices(["open", "vs_raise", "vs_shove", "opener_reshove"], weights=[5, 4, 2, 2])[0]
    w = comb if EVAL else 0.5 * comb + 0.5 / 169                            # training: more of the playable hands (eval: the true distribution)
    if kind == "open":
        P = rng.choice(POS[:-1]); f = CH["open"][P][key]; hero = P
        toks = folds(0, POS.index(P)); opts = ["fold", f"{RAISE:.1f}bb", "allin"]; pot = 1.5; raises = 0; name = f"open_{P}"
        probs = lambda h: dict(zip(opts, f[h]))
    elif kind == "vs_raise":
        node = rng.choice(list(CH["vs_raise"])); Q, P = node.split("_vs_"); f = CH["vs_raise"][node][key]; hero = Q
        toks = folds(0, POS.index(P)) + [f"{P} raises to {RAISE:.1f}bb"] + folds(POS.index(P) + 1, POS.index(Q))
        opts = ["fold", "call", "allin"]; pot = 1.5 - BLIND.get(P, 0) + RAISE; raises = 1; name = "raise_" + node
        probs = lambda h: dict(zip(opts, f[h]))
    elif kind == "vs_shove":
        node = rng.choice(list(CH["vs_shove"])); Q, P = node.split("_vs_"); f = CH["vs_shove"][node][key]; hero = Q
        toks = folds(0, POS.index(P)) + [f"{P} goes all-in"] + folds(POS.index(P) + 1, POS.index(Q))
        opts = ["fold", "call"]; pot = 1.5 - BLIND.get(P, 0) + S; raises = 1; name = "shove_" + node
        probs = lambda h: {"fold": 1 - f[h], "call": f[h]}
    else:
        node = rng.choice(list(CH["opener_vs_reshove"])); P, Q = node.split("_vs_"); f = CH["opener_vs_reshove"][node][key]; hero = P
        toks = folds(0, POS.index(P)) + [f"{P} raises to {RAISE:.1f}bb"] + folds(POS.index(P) + 1, POS.index(Q)) + [f"{Q} goes all-in"] + folds(POS.index(Q) + 1, 6)
        opts = ["fold", "call"]; pot = 1.5 - BLIND.get(P, 0) - BLIND.get(Q, 0) + RAISE + S; raises = 2; name = "reshove_" + node
        rr = np.array([r[1] for r in CH["open"][P][key]]); w = w * rr                   # the opener only gets here with its raising hands
        if w.sum() <= 0: return None
        probs = lambda h: {"fold": 1 - f[h], "call": f[h]}
    h = rng.choices(range(169), weights=w)[0]; cards = rng.choice(COMBOS[h]); p = {k: float(v) for k, v in probs(h).items()}
    st = {"street": "preflop", "hero_position": hero, "hero_cards": f"{cards[0]} {cards[1]}", "action_so_far": ", ".join(toks) if toks else "no action yet",
          "pot_bb": round(pot, 1), "players_still_in": 6 - sum(1 for t in toks if t.endswith("folds")), "raises_so_far": raises, "effective_stack_bb": S}
    return S, name, st, opts, p

if __name__ == "__main__":
    evalmode = "eval" in OUT
    with open(OUT, "w") as fo:
        k = 0
        while k < N_OUT:
            res = sample()
            if res is None: continue
            S, name, st, opts, p = res
            if sum(p.values()) <= 0: continue
            if not EVAL and p.get("fold", 0) > 0.99 and rng.random() < 0.5: continue      # training: half of the trivial folds dropped
            label = max(p, key=p.get) if evalmode else rng.choices(list(p), weights=list(p.values()))[0]
            rec = {"state": st, "questions": {"action": {"type": "choice", "instructions": instr(S), "criteria": {o: None for o in opts}, "label": label, "src": "rj6_charts"}},
                   "meta": {"node": name, "players": 6, "chart_probs": {o: round(v, 3) for o, v in p.items()}}}
            fo.write(json.dumps(rec) + "\n"); k += 1
    print("wrote", N_OUT, OUT)
