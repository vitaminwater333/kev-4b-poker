"""Raise / re-shove / fold charts, 8-30bb, no antes, chip EV, equal stacks S.
Actions: open fold / min-raise to 2bb / shove; versus a min-raise: fold / call / re-shove (the SB behind a
button raise may only fold or re-shove); versus a shove: call / fold.  After a raise is called the hand goes
to the flop; its value is modelled as the pot split by equity with realization (in position 1.1, out of position 0.9).
Limping is not in the tree.  Solved by extensive-form fictitious play (reach-weighted averaging)."""
import sys, json, time, numpy as np
from hands import CLASSES
M = 169; R_IP, R_OOP = 1.1, 0.9
E = np.load("equity2.npz")["E"].astype(np.float32); C2 = np.load("equity2.npz")["C"].astype(np.float32)
comb = C2.sum(1) / C2.sum()

def realize(e):  # share of the pot for the in-position player with equity e
    return e * R_IP / (e * R_IP + (1 - e) * R_OOP)

# ---- tree -------------------------------------------------------------------
class D:
    def __init__(s, p, acts, name): s.p, s.acts, s.name = p, acts, name
class T:
    def __init__(s, c, kind, live, ip=None): s.c, s.kind, s.live, s.ip = c, kind, live, ip

def tree3(S):
    F = lambda c, w: T(c, "fold", [w])
    SH = lambda c, live: T(c, "show", live)
    PO = lambda c, ip, oop: T(c, "post", [ip, oop], ip)
    return D(0, {
      "fold": D(1, {"fold": F([0, .5, 1], 2),
                    "raise": D(2, {"fold": F([0, 2, 1], 1), "call": PO([0, 2, 2], 2, 1),
                                   "shove": D(1, {"fold": F([0, 2, S], 2), "call": SH([0, S, S], [1, 2])}, "sb_vs_3bet")}, "bb_vs_sb_raise"),
                    "shove": D(2, {"fold": F([0, .5, 1], 1), "call": SH([0, S, S], [1, 2])}, "bb_vs_sb_shove")}, "sb_open"),
      "raise": D(1, {"fold": D(2, {"fold": F([2, .5, 1], 0), "call": PO([2, .5, 2], 0, 2),
                                   "shove": D(0, {"fold": F([2, .5, S], 2), "call": SH([S, .5, S], [0, 2])}, "btn_vs_bb_3bet")}, "bb_vs_btn_raise"),
                     "shove": D(2, {"fold": D(0, {"fold": F([2, S, 1], 1), "call": SH([S, S, 1], [0, 1])}, "btn_vs_sb_3bet"),
                                    "call": D(0, {"fold": SH([2, S, S], [1, 2]), "call": SH([S, S, S], [0, 1, 2])}, "btn_vs_sb_3bet_bb_call")}, "bb_vs_sb_3bet")}, "sb_vs_btn_raise"),
      "shove": D(1, {"fold": D(2, {"fold": F([S, .5, 1], 0), "call": SH([S, .5, S], [0, 2])}, "bb_vs_btn_shove"),
                     "call": D(2, {"fold": SH([S, S, 1], [0, 1]), "call": SH([S, S, S], [0, 1, 2])}, "bb_vs_two_allins")}, "sb_vs_btn_shove"),
    }, "btn_open")

def tree2(S):   # heads-up: 0 = SB (button, in position), 1 = BB
    F = lambda c, w: T(c, "fold", [w])
    return D(0, {"fold": F([.5, 1], 1),
                 "raise": D(1, {"fold": F([2, 1], 0), "call": T([2, 2], "post", [0, 1], 0),
                                "shove": D(0, {"fold": F([2, S], 1), "call": T([S, S], "show", [0, 1])}, "sb_vs_3bet")}, "bb_vs_raise"),
                 "shove": D(1, {"fold": F([.5, 1], 0), "call": T([S, S], "show", [0, 1])}, "bb_vs_shove")}, "sb_open")

# ---- weight tensors -----------------------------------------------------------
def tensors(n):
    if n == 2:
        N = C2
        pair = lambda i, j: N * (E if i == 0 else E.T)                     # share of i vs j
        post = lambda ip, oop: N * (realize(E) if ip == 0 else realize(E.T))
        return N, pair, post, None
    d = np.load("equity3.npz"); N = d["N"].reshape(M, M, M); T3 = [d[f"T{i}"].reshape(M, M, M) for i in range(3)]
    def bc(mat, i, j):   # broadcast a [i,j] matrix into the 3-d tensor axes
        sh = [1, 1, 1]; sh[i] = M; sh[j] = M
        return (mat if i < j else mat.T).reshape(sh)
    cache = {}
    Eb = {}
    for i in range(3):
        for j in range(3):
            if i == j: continue
            sh = [1, 1, 1]; sh[i] = M; sh[j] = M
            Eb[(i, j)] = (E.reshape(sh) if i < j else E.T.reshape(sh))
    pair = lambda i, j: cache.setdefault(("p", i, j), (N * Eb[(i, j)]).astype(np.float32))
    def post(ip, oop):
        k = ("r", ip, oop)
        if k not in cache:
            sh = [1, 1, 1]; sh[ip] = M; sh[oop] = M
            rm = realize(E)                    # rm[h_ip, h_oop]
            cache[k] = (N * (rm.reshape(sh) if ip < oop else rm.T.reshape(sh))).astype(np.float32)
        return cache[k]
    return N.astype(np.float32), pair, post, [t.astype(np.float32) for t in T3]

def contract(X, p, vecs):
    """sum X over all axes except p, weighting axis a by vecs[a]; returns vector over axis p."""
    n = X.ndim; Y = X
    for a in sorted([a for a in range(n) if a != p], reverse=True):
        Y = np.tensordot(Y, vecs[a], axes=([a], [0]))
    return Y

# ---- solver -------------------------------------------------------------------
def solve(n, S, iters, log=None):
    root = tree3(S) if n == 3 else tree2(S)
    N, pair, post, T3 = tensors(n) if n == 2 or not hasattr(solve, "t3") else solve.t3
    if n == 3: solve.t3 = (N, pair, post, T3)
    nodes = []
    def walk(x):
        if isinstance(x, D):
            nodes.append(x); x.avg = np.full((M, len(x.acts)), 1.0 / len(x.acts), np.float32)
            for c in x.acts.values(): walk(c)
    walk(root)
    one = np.ones(M, np.float32)

    def term_value(t, p, reach):
        pot = sum(t.c); cp = t.c[p]
        base = contract(N, p, reach)
        if p not in t.live: return -cp * base
        if t.kind == "fold": return (pot - cp) * base
        if t.kind == "show" and len(t.live) == 2:
            o = [q for q in t.live if q != p][0]
            return pot * contract(pair(p, o), p, reach) - cp * base
        if t.kind == "show": return pot * contract(T3[p], p, reach) - cp * base
        o = [q for q in t.live if q != p][0]
        sh = contract(post(p, o), p, reach) if p == t.ip else base - contract(post(o, p), p, reach)
        return pot * sh - cp * base

    def br(x, p, reach):
        """returns value vector for p; stores x.br (one-hot [M, A]) at p's nodes."""
        if isinstance(x, T): return term_value(x, p, reach)
        keys = list(x.acts)
        if x.p == p:
            vals = np.stack([br(x.acts[k], p, reach) for k in keys], 1)
            b = np.zeros_like(vals); b[np.arange(M), vals.argmax(1)] = 1; x.br = b
            return vals.max(1)
        out = 0
        for i, k in enumerate(keys):
            r = dict(reach); r[x.p] = reach[x.p] * x.avg[:, i]
            out = out + br(x.acts[k], p, r)
        return out

    def update(x, p, ra, rb, alpha):
        if isinstance(x, T): return
        keys = list(x.acts)
        if x.p == p:
            wa = (1 - alpha) * ra; wb = alpha * rb; den = wa + wb
            new = (wa[:, None] * x.avg + wb[:, None] * x.br) / np.maximum(den, 1e-12)[:, None]
            x.avg = np.where(den[:, None] > 1e-12, new, x.avg).astype(np.float32)
            for i, k in enumerate(keys): update(x.acts[k], p, ra * x.old[:, i], rb * x.br[:, i], alpha)
        else:
            for k in keys: update(x.acts[k], p, ra, rb, alpha)

    for t in range(1, iters + 1):
        for x in nodes: x.old = x.avg.copy()
        brs = {}
        for p in range(n):
            br(root, p, {q: one for q in range(n)})
            for x in nodes:
                if x.p == p: brs[id(x)] = x.br
        for x in nodes: x.br = brs[id(x)]
        a = 1.0 / (t + 1)
        for p in range(n): update(root, p, one, one, a)
        if log and t % 50 == 0: print(f"  iter {t}", flush=True)
    return {x.name: x.avg for x in nodes}, {x.name: list(x.acts) for x in nodes}

if __name__ == "__main__":
    n = int(sys.argv[1]); iters = int(sys.argv[2]); grid = [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(8, 31))
    out = {"grid": grid, "classes": CLASSES, "players": n, "nodes": {}}
    for S in grid:
        t0 = time.time(); strat, acts = solve(n, float(S), iters)
        msg = []
        for name, a in strat.items():
            out["nodes"].setdefault(name, {"acts": acts[name], "by_stack": {}})
            out["nodes"][name]["by_stack"][str(S)] = [[round(float(v), 3) for v in row] for row in a]
            if name in ("btn_open", "sb_open"):
                msg.append(name + " " + " ".join(f"{k} {100 * float((a[:, i] * comb).sum()):.1f}" for i, k in enumerate(acts[name])))
        print(f"{S:g} {'3h' if n == 3 else 'hu'} " + " | ".join(msg) + f" ({time.time() - t0:.0f}s)", flush=True)
        if len(sys.argv) <= 4: json.dump(out, open(f"rj_{'3h' if n == 3 else 'hu'}.json", "w"))
    print("DONE")
