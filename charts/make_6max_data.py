"""6-max cash short-stack pre-flop training spots from the solved push/fold charts (pf_6max.json), in PokerBench/Kev format.
Spots: a first-in shove or fold from UTG/HJ/CO/BTN/SB; a call or fold facing that shove; an overcall or fold facing shove + call.
Stacks up to 12 BB only: deeper than that a min-raise belongs in the menu (raise / re-shove charts, stage 2).
Hand drawn by combos; label sampled from the chart's mixed strategy (eval sets: the chart's main play).
usage: python make_6max_data.py N OUT.jsonl [seed] [charts json]"""
import json, random, sys, numpy as np
from hands import CLASSES, COMBOS
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 17)
N_OUT = int(sys.argv[1]); OUT = sys.argv[2]; CH = json.load(open(sys.argv[4] if len(sys.argv) > 4 else "pf_6max.json"))
C2 = np.load("equity2.npz")["C"]; comb = C2.sum(1) / C2.sum()
POS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]; BLIND = {"SB": 0.5, "BB": 1.0}
MAX_S = 12.0

def instr(S):
    return (f"You are playing 6-max No Limit Texas Hold'em (cash game, blinds 0.5/1). The effective stack is {S:g} big blinds. "
            f"Choose the game-theory-optimal action for the hero.")

def grid():
    return [g for g in CH["grid"] if g <= MAX_S]

def sample():
    S0 = rng.choice(grid()); S = round(S0 + rng.uniform(-0.3, 0.3), 1); key = str(S0)
    kind = rng.choices(["open", "call", "overcall"], weights=[5, 4, 1])[0]
    if kind == "open":
        P = rng.choice(POS[:-1]); f = np.array(CH["open"][P][key]); hero = P
        toks = [f"{q} folds" for q in POS[:POS.index(P)]]; opts = ["fold", "allin"]; acts = ("fold", "allin"); pot = 1.5; raises = 0; name = f"open_{P}"
    elif kind == "call":
        nodes = [k for k in CH["call"] if key in CH["call"][k]]; node = rng.choice(nodes); Q, P = node.split("_vs_")
        f = np.array(CH["call"][node][key]); hero = Q
        toks = [f"{q} folds" for q in POS[:POS.index(P)]] + [f"{P} goes all-in"] + [f"{q} folds" for q in POS[POS.index(P) + 1:POS.index(Q)]]
        opts = ["fold", "call"]; acts = ("fold", "call"); pot = 1.5 - BLIND.get(P, 0) + S; raises = 1; name = node
    else:
        nodes = [k for k in CH["overcall"] if key in CH["overcall"][k]]
        if not nodes: return None
        node = rng.choice(nodes); K, rest = node.split("_vs_"); P, Q = rest.split("_")
        f = np.array(CH["overcall"][node][key]); hero = K
        toks = [f"{q} folds" for q in POS[:POS.index(P)]] + [f"{P} goes all-in"] + [f"{q} folds" for q in POS[POS.index(P) + 1:POS.index(Q)]] + [f"{Q} calls"] + [f"{q} folds" for q in POS[POS.index(Q) + 1:POS.index(K)]]
        opts = ["fold", "call"]; acts = ("fold", "call"); pot = 1.5 - BLIND.get(P, 0) - BLIND.get(Q, 0) + 2 * S; raises = 1; name = node
    h = rng.choices(range(169), weights=comb)[0]; cards = rng.choice(COMBOS[h])
    p = {acts[0]: float(1 - f[h]), acts[1]: float(f[h])}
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
            label = max(p, key=p.get) if evalmode else rng.choices(list(p), weights=list(p.values()))[0]
            rec = {"state": st, "questions": {"action": {"type": "choice", "instructions": instr(S), "criteria": {o: None for o in opts}, "label": label, "src": "6max_charts"}},
                   "meta": {"node": name, "players": 6, "chart_probs": {o: round(v, 3) for o, v in p.items()}}}
            fo.write(json.dumps(rec) + "\n"); k += 1
    print("wrote", N_OUT, OUT)
