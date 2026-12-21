"""6-max push/fold charts, chip EV, equal effective stacks S, blinds 0.5/1, no antes (cash game).
First-in opener P in {UTG, HJ, CO, BTN, SB} shoves or folds; every player behind, in order, calls or folds; after one
call, the players still to act may overcall (a 3-way all-in); a fourth player is assumed to fold (rare at these depths).
Equities: heads-up from equity2.npz (exact card removal for the pair), 3-way from equity3.npz (random deals, removal exact
for the three players in the pot); card removal against players not in the pot is ignored.
Solved per opener position by fictitious play over the 169 hand classes.
usage: python solve_6max_pf.py ITERS [stacks e.g. 5,6,...,25]  -> pf_6max.json"""
import sys, json, time, numpy as np
from hands import CLASSES
M = 169
E = np.load("equity2.npz")["E"].astype(np.float64); C2 = np.load("equity2.npz")["C"].astype(np.float64)
d3 = np.load("equity3.npz"); N3 = d3["N"].reshape(M, M, M).astype(np.float32); T3 = d3["T0"].reshape(M, M, M).astype(np.float32)
comb = C2.sum(1) / C2.sum()
POS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]; BLIND = {"SB": 0.5, "BB": 1.0}

def share3(a, b, c):
    """per-class share of a 3-way pot for the player whose class is on axis 0, versus ranges b (axis 1) and c (axis 2).
    Returns (weighted share sum, weight) vectors over axis 0, so share = s / w."""
    s = np.tensordot(np.tensordot(T3, c, axes=([2], [0])), b, axes=([1], [0]))
    w = np.tensordot(np.tensordot(N3, c, axes=([2], [0])), b, axes=([1], [0]))
    return s.astype(np.float64), w.astype(np.float64)

def hu(h_rng):
    """versus a range r over classes: probability-weight and equity-weighted sums for every hand h (pair removal via C2)."""
    w = C2 @ h_rng; e = (C2 * E) @ h_rng; return w, e

def solve(S, P, iters):
    p0 = POS.index(P); behind = POS[p0 + 1:]; m = len(behind)
    shove = np.full(M, 0.5); call = [np.full(M, 0.2) for _ in range(m)]; over = [[np.full(M, 0.1) for _ in range(m)] for _ in range(m)]   # over[j][k]: k overcalls after j called
    tot = C2.sum(1)                                                        # combos of any opponent hand given h (normaliser)
    for t in range(1, iters + 1):
        a = 1.0 / (t + 1)
        # ---- opener best response
        ev_sh = np.zeros(M); p_reach = np.ones(M)                         # probability that everyone before j folded (given opener hand)
        for j in range(m):
            wj, ej = hu(call[j]); pc = wj / tot                          # P(j calls | h)
            # j calls: later players may overcall
            p_no_over = np.ones(M); ev_3 = np.zeros(M)
            for k in range(j + 1, m):
                wk, _ = hu(over[j][k]); po = wk / tot
                s, w = share3(np.ones(M), call[j], over[j][k]); sh3 = np.divide(s, w, out=np.zeros(M), where=w > 0)
                dead = sum(BLIND.get(q, 0) for q in behind if q not in (behind[j], behind[k]))
                ev_3 += p_no_over * po * (sh3 * (3 * S + dead) - S)
                p_no_over *= (1 - po)
            eq = np.divide(ej, wj, out=np.zeros(M), where=wj > 0)
            dead2 = sum(BLIND.get(q, 0) for q in behind if q != behind[j])
            ev_sh += p_reach * pc * (p_no_over * (eq * (2 * S + dead2) - S) + ev_3)
            p_reach *= (1 - pc)
        ev_sh += p_reach * (1.5 - BLIND.get(P, 0))                        # everyone folds: take the blinds (net of the opener's own blind)
        ev_fold = -BLIND.get(P, 0)
        br_sh = (ev_sh > ev_fold).astype(float)
        # ---- callers (no earlier caller) and overcallers
        ws, es = hu(shove)
        new_call = []; new_over = [[None] * m for _ in range(m)]
        for j in range(m):
            q = behind[j]; fold_v = -BLIND.get(q, 0)
            eqj = np.divide(es, ws, out=np.zeros(M), where=ws > 0)           # equity of j's hand versus the shoving range (hu() is from the hand's own view)
            p_no_over = np.ones(M); ev3 = np.zeros(M)
            for k in range(j + 1, m):
                wk, _ = hu(over[j][k]); po = wk / C2.sum(1)
                s, w = share3(np.ones(M), shove, over[j][k]); sh = np.divide(s, w, out=np.zeros(M), where=w > 0)
                dead = sum(BLIND.get(x, 0) for x in behind if x not in (q, behind[k]))
                ev3 += p_no_over * po * (sh * (3 * S + dead) - S); p_no_over *= (1 - po)
            dead2 = sum(BLIND.get(x, 0) for x in behind if x != q)
            ev_call = p_no_over * (eqj * (2 * S + dead2) - S) + ev3
            new_call.append((ev_call > fold_v).astype(float))
            for k in range(j + 1, m):
                qk = behind[k]; s, w = share3(np.ones(M), shove, call[j]); sh = np.divide(s, w, out=np.zeros(M), where=w > 0)
                dead = sum(BLIND.get(x, 0) for x in behind if x not in (q, qk))
                new_over[j][k] = ((sh * (3 * S + dead) - S) > -BLIND.get(qk, 0)).astype(float)
        shove = (1 - a) * shove + a * br_sh
        for j in range(m):
            call[j] = (1 - a) * call[j] + a * new_call[j]
            for k in range(j + 1, m): over[j][k] = (1 - a) * over[j][k] + a * new_over[j][k]
    return shove, call, over, behind

if __name__ == "__main__":
    iters = int(sys.argv[1]); grid = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [float(s) for s in range(5, 26)]
    out = {"grid": grid, "classes": CLASSES, "model": "6-max push/fold, chip EV, no antes, up to 3-way all-ins", "open": {}, "call": {}, "overcall": {}}
    for S in grid:
        for P in POS[:-1]:
            t0 = time.time(); sh, call, over, behind = solve(S, P, iters)
            out["open"].setdefault(P, {})[str(S)] = [round(float(v), 3) for v in sh]
            for j, q in enumerate(behind):
                out["call"].setdefault(f"{q}_vs_{P}", {})[str(S)] = [round(float(v), 3) for v in call[j]]
                for k in range(j + 1, len(behind)):
                    out["overcall"].setdefault(f"{behind[k]}_vs_{P}_{q}", {})[str(S)] = [round(float(v), 3) for v in over[j][k]]
            print(f"S={S:g} {P}: shove {100 * float((sh * comb).sum()):.1f}% | first caller {behind[0]} calls {100 * float((call[0] * comb).sum()):.1f}% ({time.time() - t0:.0f}s)", flush=True)
        json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else "pf_6max.json", "w"))
    print("DONE", flush=True)
