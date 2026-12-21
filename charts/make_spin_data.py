"""Short-stack Spin & Go pre-flop training spots from the solved charts, in PokerBench/Kev format.
Each spot: a node of the solved tree, a stack depth, a hero hand drawn by how often the hero reaches that node,
and a label sampled from the chart's mixed strategy (eval sets use the chart's main play)."""
import json, random, sys, numpy as np
from hands import CLASSES, COMBOS
import solve_rj as SR
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 11)
N_OUT = int(sys.argv[1]); OUT = sys.argv[2]
C2 = np.load("equity2.npz")["C"]; comb = C2.sum(1) / C2.sum()
RJ = {3: json.load(open("rj_3h.json")), 2: json.load(open("rj_hu.json"))}
PF = {"hu": json.load(open("hu_pushfold.json")), "3h": json.load(open("3h_pushfold.json"))}
POS = {3: ["BTN", "SB", "BB"], 2: ["SB", "BB"]}          # solver player order
PREFIX = {3: ["UTG folds", "HJ folds", "CO folds"], 2: ["UTG folds", "HJ folds", "CO folds", "BTN folds"]}

def instr(n, S):
    table = "a 3-handed" if n == 3 else "a heads-up"
    return (f"You are playing {table} Spin & Go (No Limit Texas Hold'em tournament, winner takes all, no antes, blinds 0.5/1). "
            f"The effective stack is {S:g} big blinds. Choose the game-theory-optimal action for the hero.")

def fmt(x): return f"{x:g}"

def walk_rj(n, S):
    """yield (node, history[(player, action)], contribs) for every decision node of the tree at stack S."""
    root = SR.tree3(S) if n == 3 else SR.tree2(S)
    out = []
    def rec(x, hist, contrib):
        if isinstance(x, SR.T): return
        out.append((x, list(hist), list(contrib)))
        for a, ch in x.acts.items():
            c = list(contrib)
            if a == "raise": c[x.p] = 2.0
            elif a == "shove": c[x.p] = S
            elif a == "call": c[x.p] = max(c)
            rec(ch, hist + [(x.p, a)], c)
    rec(root, [], [0, .5, 1] if n == 3 else [.5, 1])
    return out

def reach(n, S, hist, hero, stack_key):
    r = np.ones(169)
    nodes = RJ[n]["nodes"]; x = SR.tree3(S) if n == 3 else SR.tree2(S)
    for p, a in hist:
        if p == hero:
            row = np.array(nodes[x.name]["by_stack"][stack_key]); r = r * row[:, list(x.acts).index(a)]
        x = x.acts[a]
    return r

def text_line(n, hist, S):
    toks = list(PREFIX[n])
    for p, a in hist:
        pos = POS[n][p]
        toks.append({"fold": f"{pos} folds", "raise": f"{pos} raises to 2bb", "shove": f"{pos} goes all-in", "call": f"{pos} calls"}[a])
    return ", ".join(toks)

def options(facing_shove, facing_raise, open_spot, S):
    if facing_shove: return ["fold", "call"]
    if facing_raise: return ["fold", "call", "allin"]
    return ["fold", "call", "2.0bb", "allin"] if S >= 8 else ["fold", "call", "allin"]

AMAP = {"fold": "fold", "raise": "2.0bb", "shove": "allin", "call": "call"}

def spot_from(n, S, hist, contrib, hero, acts, probs, h):
    cards = rng.choice(COMBOS[h]); cs = f"{cards[0]} {cards[1]}"
    shoves = [a for p, a in hist if a == "shove"]; raises = [a for p, a in hist if a in ("raise", "shove")]
    folded = sum(1 for p, a in hist if a == "fold")
    st = {"street": "preflop", "hero_position": POS[n][hero], "hero_cards": cs, "action_so_far": text_line(n, hist, S),
          "pot_bb": round(sum(contrib), 1), "players_still_in": n - folded, "raises_so_far": len(raises), "effective_stack_bb": S}
    opts = options(bool(shoves), bool(raises) and not shoves, not raises, S)
    p = {AMAP[a]: float(v) for a, v in zip(acts, probs)}
    p = {o: p.get(o, 0.0) for o in opts}; z = sum(p.values()) or 1
    p = {o: v / z for o, v in p.items()}
    return st, opts, p

def sample_rj(n, S_int):
    key = str(S_int) if str(S_int) in RJ[n]["nodes"]["btn_open" if n == 3 else "sb_open"]["by_stack"] else f"{float(S_int)}"
    nodes = walk_rj(n, float(S_int))
    w = [3.0 if not hist else 1.0 for x, hist, c in nodes]
    x, hist, contrib = rng.choices(nodes, weights=w)[0]
    hero = x.p; r = reach(n, float(S_int), hist, hero, key) * comb
    if r.sum() < 1e-9: return None
    h = rng.choices(range(169), weights=r)[0]
    row = RJ[n]["nodes"][x.name]["by_stack"][key][h]
    S = round(S_int + rng.uniform(-0.4, 0.4), 1)
    return n, S, x.name, spot_from(n, S, hist, contrib, hero, list(x.acts), row, h)

def sample_pf():
    which = rng.choice(["hu", "hu", "3h", "3h", "3h"]); d = PF[which]
    grid = [g for g in d["grid"] if g < 8]; S0 = rng.choice(grid); S = round(S0 + rng.uniform(-0.2, 0.2), 1)
    if which == "hu":
        spot = rng.choice(["push", "push", "call"]); f = np.array(d[spot][str(S0)])
        n = 2; hist = [] if spot == "push" else [(0, "shove")]; hero = 0 if spot == "push" else 1
        contrib = [.5, 1] if spot == "push" else [S, 1]; acts = ["fold", "shove" if spot == "push" else "call"]
        if rng.random() < 0.5:     # same spot 3-handed after the button folds
            n = 3; hist = [(0, "fold")] + [(p + 1, a) for p, a in hist]; hero += 1; contrib = [0] + contrib
        name = "hu_" + spot
    else:
        spot = rng.choice(["btn_push", "btn_push", "sb_call", "bb_call", "bb_overcall"]); f = np.array(d[spot][str(S0)])
        n = 3; hist, hero, contrib = {"btn_push": ([], 0, [0, .5, 1]), "sb_call": ([(0, "shove")], 1, [S, .5, 1]),
                                      "bb_call": ([(0, "shove"), (1, "fold")], 2, [S, .5, 1]), "bb_overcall": ([(0, "shove"), (1, "call")], 2, [S, S, 1])}[spot]
        acts = ["fold", "shove" if spot == "btn_push" else "call"]; name = spot
    wts = comb.copy()
    if spot == "bb_overcall": pass
    h = rng.choices(range(169), weights=wts)[0]
    probs = [1 - f[h], f[h]]
    return n, S, name, spot_from(n, S, hist, contrib, hero, acts, probs, h)

if __name__ == "__main__":
    evalmode = "eval" in OUT
    with open(OUT, "w") as fo:
        k = 0
        while k < N_OUT:
            u = rng.random()
            res = sample_pf() if u < 0.2 else sample_rj(3 if u < 0.8 else 2, rng.randint(8, 30))
            if res is None: continue
            n, S, name, (st, opts, p) = res
            best = max(p, key=p.get)
            label = best if evalmode else rng.choices(list(p), weights=list(p.values()))[0]
            rec = {"state": st, "questions": {"action": {"type": "choice", "instructions": instr(n, S), "criteria": {o: None for o in opts}, "label": label, "src": "spin_charts"}},
                   "meta": {"node": name, "players": n, "chart_probs": {o: round(v, 3) for o, v in p.items()}}}
            fo.write(json.dumps(rec) + "\n"); k += 1
    print("wrote", N_OUT, OUT)
