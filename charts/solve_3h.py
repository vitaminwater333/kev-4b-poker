"""3-handed push/fold Nash, equal stacks S bb, blinds 0.5/1, no antes, chip EV (winner-take-all).
Button shoves or folds. Facing the shove: SB calls or folds; BB calls (SB folded) or overcalls (SB called).
If the button folds, SB vs BB is the heads-up chart. Fictitious play on class-triple tensors [btn, sb, bb]."""
import sys, json, numpy as np
from hands import CLASSES
src = sys.argv[1] if len(sys.argv) > 1 else "equity3.npz"
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
d = np.load(src); N = d["N"].astype(np.float32); T = [d[f"T{i}"].astype(np.float32) for i in range(3)]
E = np.load("equity2.npz")["E"].astype(np.float32); C2 = np.load("equity2.npz")["C"]
comb = C2.sum(1) / C2.sum()
M = 169
N3 = N.reshape(M, M, M)
NEbk = (N3 * E[:, None, :]).reshape(M, -1)          # BTN share vs BB, summed
NEbs = (N3 * E[:, :, None]).reshape(M, -1)          # BTN share vs SB
Nf = N.reshape(M, -1); T0 = T[0].reshape(M, -1); T1 = T[1].reshape(M, -1); T2 = T[2].reshape(M, -1)
denB = Nf.sum(1)

def Cc(X, u, v): return X @ np.outer(u, v).ravel()           # contract sb,bb -> [btn]

def solve(S, iters=ITERS):
    p = np.full(M, .5, np.float32); cs = p.copy(); c1 = p.copy(); c2 = p.copy()
    for t in range(1, iters + 1):
        # button
        ev = (1.5 * Cc(Nf, 1 - cs, 1 - c1) + (2 * S + .5) * Cc(NEbk, 1 - cs, c1) - S * Cc(Nf, 1 - cs, c1)
              + (2 * S + 1) * Cc(NEbs, cs, 1 - c1) - S * Cc(Nf, cs, 1 - c1) + 3 * S * Cc(T0, cs, c2) - S * Cc(Nf, cs, c2)) / denB
        bp = (ev > 0).astype(np.float32)
        # contractions over the button hand, weighted by its shove frequency
        yN = (p @ Nf).reshape(M, M); y1 = (p @ T1).reshape(M, M); y2 = (p @ T2).reshape(M, M)
        ys = (p @ NEbs).reshape(M, M); yk = (p @ NEbk).reshape(M, M)
        # small blind facing the shove  [s,k] contracted over k
        den = yN.sum(1)
        ev = (3 * S * (y1 @ c2) - S * (yN @ c2) + (2 * S + 1) * ((yN - ys) @ (1 - c2)) - S * (yN @ (1 - c2))) / np.maximum(den, 1e-9)
        bs = ((ev > -.5) & (den > 1e-9)).astype(np.float32)
        # big blind, SB folded  [s,k] contracted over s
        den = (1 - cs) @ yN
        ev = ((2 * S + .5) * ((1 - cs) @ (yN - yk)) - S * den) / np.maximum(den, 1e-9)
        b1 = ((ev > -1) & (den > 1e-9)).astype(np.float32)
        den = cs @ yN
        ev = (3 * S * (cs @ y2) - S * den) / np.maximum(den, 1e-9)
        b2 = ((ev > -1) & (den > 1e-9)).astype(np.float32)
        a = 1 / (t + 1)
        p += a * (bp - p); cs += a * (bs - cs); c1 += a * (b1 - c1); c2 += a * (b2 - c2)
    return p, cs, c1, c2

if __name__ == "__main__":
    grid = [round(x, 1) for x in np.arange(1.0, 30.01, 0.5)]
    if len(sys.argv) > 3: grid = [float(x) for x in sys.argv[3].split(",")]
    res = {}
    for S in grid:
        r = solve(S); res[S] = r
        pc = [round(100 * float((x * comb).sum()), 1) for x in r]
        print(f"{S} BTN shoves {pc[0]} SB calls {pc[1]} BB calls {pc[2]} BB overcalls {pc[3]}", flush=True)
    names = ["btn_push", "sb_call", "bb_call", "bb_overcall"]
    out = {"grid": grid, "classes": CLASSES}
    for i, nm in enumerate(names):
        out[nm] = {str(S): [round(float(x), 3) for x in res[S][i]] for S in grid}
        mx = {}
        for k, h in enumerate(CLASSES):
            ok = [S for S in grid if res[S][i][k] >= .5]
            mx[h] = None if not ok else (max(ok) if max(ok) < grid[-1] else f"{grid[-1]:g}+")
        out[nm + "_max"] = mx
        out[nm + "_pct"] = {str(S): round(100 * float((res[S][i] * comb).sum()), 1) for S in grid}
    if len(sys.argv) <= 3: json.dump(out, open("3h_pushfold.json", "w")); print("DONE")
