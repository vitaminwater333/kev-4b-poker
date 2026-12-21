"""Heads-up push/fold Nash (SB shoves or folds, BB calls or folds), no antes.
Stacks S = effective stack in bb at the start of the hand (blinds 0.5/1 included)."""
import json, numpy as np
from hands import CLASSES
d = np.load("equity2.npz"); E, C = d["E"], d["C"]

def solve(S, iters=3000):
    s = np.full(169, 0.5); c = np.full(169, 0.5)   # average strategies
    for t in range(1, iters + 1):
        # SB best response to c
        win_called = E * 2 * S - S                      # [i,j] net for SB when called
        ev_push = (C * ((1 - c)[None, :] * 1.0 + c[None, :] * win_called)).sum(1) / C.sum(1)
        br_s = (ev_push > -0.5).astype(float)
        # BB best response to s
        wts = C * s[:, None]                            # weight of SB hand i given BB j
        ev_call = (wts * ((1 - E) * 2 * S - S)).sum(0) / np.maximum(wts.sum(0), 1e-12)
        br_c = (ev_call > -1.0).astype(float)
        s += (br_s - s) / (t + 1); c += (br_c - c) / (t + 1)
    return s, c, ev_push, ev_call

if __name__ == "__main__":
    grid = [round(x, 1) for x in np.arange(1.0, 30.01, 0.5)]
    push, call, pct = {}, {}, {}
    comb = C.sum(1) / C.sum()                            # class frequency (combos)
    for S in grid:
        s, c, _, _ = solve(S)
        push[S] = s; call[S] = c
        pct[S] = (round(100 * float((s * comb).sum()), 1), round(100 * float((c * comb).sum()), 1))
        print(S, "push %", pct[S][0], "call %", pct[S][1], flush=True)
    def thresh(tab):
        out = {}
        for k, h in enumerate(CLASSES):
            ok = [S for S in grid if tab[S][k] >= 0.5]
            out[h] = None if not ok else (max(ok) if max(ok) < grid[-1] else "30+")
        return out
    json.dump({"grid": grid, "classes": CLASSES,
               "push": {str(S): [round(float(x), 3) for x in push[S]] for S in grid},
               "call": {str(S): [round(float(x), 3) for x in call[S]] for S in grid},
               "pct": {str(S): pct[S] for S in grid},
               "push_max": thresh(push), "call_max": thresh(call)},
              open("hu_pushfold.json", "w"))
    print("DONE")
