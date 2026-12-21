"""3-handed Spin & Go raise / re-shove / fold with a stack per seat (BTN, SB, BB), on the GPU (torch).
Same tree and model as solve_rj.py (chip EV, no antes, min-raise to 2bb, post-flop value = pot split by equity with realization
IP 1.1 / OOP 0.9), but each player has its own stack: a shove commits that player's stack, a two-way all-in plays for
min(stacks) (the rest goes back), and a three-way all-in has a main pot (3 x smallest) and a side pot between the two
biggest stacks. Each worker draws random layouts, solves them and writes training spots straight away
(state.stacks_bb = every seat's stack, effective_stack_bb = the hero's effective stack vs the players still in).
usage: python solve_seats3.py SEED N_LAYOUTS OUT.jsonl [iters 300]   ("eval" in OUT: labels are the main play, true hand mix)"""
import sys, json, random, time, numpy as np, torch
from hands import CLASSES, COMBOS
dev = "cuda" if torch.cuda.is_available() else "cpu"
M = 169; R_IP, R_OOP = 1.1, 0.9
E = torch.tensor(np.load("equity2.npz")["E"], dtype=torch.float32, device=dev); C2 = np.load("equity2.npz")["C"].astype(np.float64)
comb = C2.sum(1) / C2.sum()
d3 = np.load("equity3.npz"); N = torch.tensor(d3["N"].reshape(M, M, M), dtype=torch.float32, device=dev)
T3 = [torch.tensor(d3[f"T{i}"].reshape(M, M, M), dtype=torch.float32, device=dev) for i in range(3)]
POS = ["BTN", "SB", "BB"]; PREFIX = ["UTG folds", "HJ folds", "CO folds"]

def realize(e): return e * R_IP / (e * R_IP + (1 - e) * R_OOP)
def bshape(i, j):
    sh = [1, 1, 1]; sh[i] = M; sh[j] = M; return sh
CACHE = {}
def pair(i, j):                       # N-weighted share of i vs j
    k = ("p", i, j)
    if k not in CACHE: CACHE[k] = N * (E.reshape(bshape(i, j)) if i < j else E.T.reshape(bshape(i, j)))
    return CACHE[k]
def post(ip, oop):
    k = ("r", ip, oop)
    if k not in CACHE:
        rm = realize(E); CACHE[k] = N * (rm.reshape(bshape(ip, oop)) if ip < oop else rm.T.reshape(bshape(ip, oop)))
    return CACHE[k]

class D:
    def __init__(s, p, acts, name): s.p, s.acts, s.name = p, acts, name
class T:
    def __init__(s, c, kind, live, ip=None): s.c, s.kind, s.live, s.ip = c, kind, live, ip

def tree(st):
    a, b, c = st
    F = lambda cc, w: T(cc, "fold", [w]); SH = lambda cc, live: T(cc, "show", live); PO = lambda cc, ip, oop: T(cc, "post", [ip, oop], ip)
    return D(0, {
      "fold": D(1, {"fold": F([0, .5, 1], 2),
                    "raise": D(2, {"fold": F([0, 2, 1], 1), "call": PO([0, 2, 2], 2, 1),
                                   "shove": D(1, {"fold": F([0, 2, c], 2), "call": SH([0, b, c], [1, 2])}, "sb_vs_3bet")}, "bb_vs_sb_raise"),
                    "shove": D(2, {"fold": F([0, .5, 1], 1), "call": SH([0, b, c], [1, 2])}, "bb_vs_sb_shove")}, "sb_open"),
      "raise": D(1, {"fold": D(2, {"fold": F([2, .5, 1], 0), "call": PO([2, .5, 2], 0, 2),
                                   "shove": D(0, {"fold": F([2, .5, c], 2), "call": SH([a, .5, c], [0, 2])}, "btn_vs_bb_3bet")}, "bb_vs_btn_raise"),
                     "shove": D(2, {"fold": D(0, {"fold": F([2, b, 1], 1), "call": SH([a, b, 1], [0, 1])}, "btn_vs_sb_3bet"),
                                    "call": D(0, {"fold": SH([2, b, c], [1, 2]), "call": SH([a, b, c], [0, 1, 2])}, "btn_vs_sb_3bet_bb_call")}, "bb_vs_sb_3bet")}, "sb_vs_btn_raise"),
      "shove": D(1, {"fold": D(2, {"fold": F([a, .5, 1], 0), "call": SH([a, .5, c], [0, 2])}, "bb_vs_btn_shove"),
                     "call": D(2, {"fold": SH([a, b, 1], [0, 1]), "call": SH([a, b, c], [0, 1, 2])}, "bb_vs_two_allins")}, "sb_vs_btn_shove"),
    }, "btn_open")

def contract(X, p, vecs):
    Y = X
    for ax in sorted([q for q in range(3) if q != p], reverse=True): Y = torch.tensordot(Y, vecs[ax], dims=([ax], [0]))
    return Y

def term_value(t, p, reach):
    base = contract(N, p, reach)
    if t.kind == "show":
        c = list(t.c); L = t.live
        if len(L) == 2:
            q, o = L; m = min(c[q], c[o]); c[q] = c[o] = m
            if p not in L: return -c[p] * base
            o = o if p == q else q
            return sum(c) * contract(pair(p, o), p, reach) - c[p] * base
        s = sorted(c); lo, mid = s[0], s[1]; cc = [min(x, mid) for x in c]
        main, side = 3 * lo, 2 * (mid - lo); top = sorted(range(3), key=lambda i: -c[i])[:2]
        v = main * contract(T3[p], p, reach)
        if p in top and side > 0: v = v + side * contract(pair(p, [i for i in top if i != p][0]), p, reach)
        return v - cc[p] * base
    pot = sum(t.c); cp = t.c[p]
    if p not in t.live: return -cp * base
    if t.kind == "fold": return (pot - cp) * base
    o = [q for q in t.live if q != p][0]
    sh = contract(post(p, o), p, reach) if p == t.ip else base - contract(post(o, p), p, reach)
    return pot * sh - cp * base

def solve(st, iters):
    root = tree(st); nodes = []
    def walk(x):
        if isinstance(x, D):
            nodes.append(x); x.avg = torch.full((M, len(x.acts)), 1.0 / len(x.acts), device=dev)
            for ch in x.acts.values(): walk(ch)
    walk(root); one = torch.ones(M, device=dev)
    def br(x, p, reach):
        if isinstance(x, T): return term_value(x, p, reach)
        keys = list(x.acts)
        if x.p == p:
            vals = torch.stack([br(x.acts[k], p, reach) for k in keys], 1)
            b = torch.zeros_like(vals); b[torch.arange(M, device=dev), vals.argmax(1)] = 1; x.br = b
            return vals.max(1).values
        out = 0
        for i, k in enumerate(keys):
            r = dict(reach); r[x.p] = reach[x.p] * x.avg[:, i]; out = out + br(x.acts[k], p, r)
        return out
    def update(x, p, ra, rb, alpha):
        if isinstance(x, T): return
        keys = list(x.acts)
        if x.p == p:
            wa = (1 - alpha) * ra; wb = alpha * rb; den = wa + wb
            new = (wa[:, None] * x.avg + wb[:, None] * x.br) / torch.clamp(den, min=1e-12)[:, None]
            x.avg = torch.where(den[:, None] > 1e-12, new, x.avg)
            for i, k in enumerate(keys): update(x.acts[k], p, ra * x.old[:, i], rb * x.br[:, i], alpha)
        else:
            for k in keys: update(x.acts[k], p, ra, rb, alpha)
    for t in range(1, iters + 1):
        for x in nodes: x.old = x.avg.clone()
        brs = {}
        for p in range(3):
            br(root, p, {q: one for q in range(3)})
            for x in nodes:
                if x.p == p: brs[id(x)] = x.br
        for x in nodes: x.br = brs[id(x)]
        a = 1.0 / (t + 1)
        for p in range(3): update(root, p, one, one, a)
    return root, {x.name: x.avg.cpu().numpy() for x in nodes}

def layout(rng):
    while True:
        A = rng.uniform(8, 30); w = np.array([rng.gammavariate(2, 1) for _ in range(3)]); st = [round(float(x) * 2) / 2 for x in 3 * A * w / w.sum()]
        if min(st) >= 8: return st

def instr(S):
    return (f"You are playing a 3-handed Spin & Go (No Limit Texas Hold'em tournament, winner takes all, no antes, blinds 0.5/1). "
            f"The effective stack is {S:g} big blinds. Choose the game-theory-optimal action for the hero.")
AMAP = {"fold": "fold", "raise": "2.0bb", "shove": "allin", "call": "call"}

def spots(rng, st, root, strat, evalmode):
    out = []
    def rec(x, hist, contrib, alive):
        if isinstance(x, T): return
        hero = x.p; others = [q for q in alive if q != hero]
        S = round(min(st[hero], max(st[q] for q in others)), 1)
        if S <= 35:
            r = np.ones(M); y = root
            for q, a in hist:
                if q == hero: r = r * strat[y.name][:, list(y.acts).index(a)]
                y = y.acts[a]
            w = (comb if evalmode else 0.5 * comb + 0.5 / M) * r
            if w.sum() > 1e-9:
                shoves = any(a == "shove" for _, a in hist); raised = any(a in ("raise", "shove") for _, a in hist)
                opts = ["fold", "call"] if shoves else ["fold", "call", "allin"] if raised else (["fold", "call", "2.0bb", "allin"] if S >= 8 else ["fold", "call", "allin"])
                n = 3 if not hist else 2
                for _ in range(n):
                    h = rng.choices(range(M), weights=w)[0]; row = strat[x.name][h]
                    pr = {o: 0.0 for o in opts}
                    for a, v in zip(x.acts, row): pr[AMAP[a]] = pr.get(AMAP[a], 0) + float(v)
                    pr = {o: pr[o] for o in opts}; z = sum(pr.values()) or 1; pr = {o: v / z for o, v in pr.items()}
                    if not evalmode and pr.get("fold", 0) > 0.99 and rng.random() < 0.5: continue
                    label = max(pr, key=pr.get) if evalmode else rng.choices(list(pr), weights=list(pr.values()))[0]
                    cards = rng.choice(COMBOS[h]); toks = list(PREFIX) + [{"fold": f"{POS[q]} folds", "raise": f"{POS[q]} raises to 2bb", "shove": f"{POS[q]} goes all-in", "call": f"{POS[q]} calls"}[a] for q, a in hist]
                    state = {"street": "preflop", "hero_position": POS[hero], "hero_cards": f"{cards[0]} {cards[1]}", "action_so_far": ", ".join(toks),
                             "pot_bb": round(sum(contrib), 1), "players_still_in": len(alive), "raises_so_far": sum(1 for _, a in hist if a in ("raise", "shove")),
                             "effective_stack_bb": S, "stacks_bb": {POS[i]: st[i] for i in range(3)}}
                    out.append({"state": state, "questions": {"action": {"type": "choice", "instructions": instr(S), "criteria": {o: None for o in opts}, "label": label, "src": "spin_seats_charts"}},
                                "meta": {"node": x.name, "stacks": st, "chart_probs": {o: round(v, 3) for o, v in pr.items()}}})
        for a, ch in x.acts.items():
            c = list(contrib); al = list(alive)
            if a == "raise": c[x.p] = 2.0
            elif a == "shove": c[x.p] = st[x.p]
            elif a == "call": c[x.p] = min(st[x.p], max(c))
            elif a == "fold": al.remove(x.p)
            rec(ch, hist + [(x.p, a)], c, al)
    rec(root, [], [0, .5, 1], [0, 1, 2])
    return out

if __name__ == "__main__":
    seed, n, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; iters = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    rng = random.Random(seed); evalmode = "eval" in OUT; k = 0; t0 = time.time()
    with open(OUT, "w") as f:
        for li in range(n):
            st = layout(rng); root, strat = solve(st, iters)
            for r in spots(rng, st, root, strat, evalmode): f.write(json.dumps(r) + "\n"); k += 1
            f.flush(); print(f"layout {li + 1}/{n} spots {k} ({time.time() - t0:.0f}s)", flush=True)
    print("SEATS3_DONE", k, flush=True)
