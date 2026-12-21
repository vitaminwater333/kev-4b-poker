"""6-max raise / re-shove / fold charts, 12-40 BB, chip EV, equal effective stacks S, blinds 0.5/1, no antes (cash game).
First-in opener P in {UTG, HJ, CO, BTN, SB}: fold / raise to RAISE BB (2.5 by default, env RJ_RAISE) / shove.
Facing the raise, each player behind in turn: fold / call / re-shove; the first player who does not fold is the opponent and the
players after them fold (multiway cold-calls are rare this short). Facing a re-shove the opener folds or calls.
Facing an opening shove each player behind folds or calls (first caller only).
After a raise is called the hand goes to the flop; its value is the pot split by equity with realization (raiser 1.0 in position / 0.9 out,
caller 0.85 / 0.7: the raiser has the initiative). A cold call can be squeezed: each player still behind re-shoves at their re-shove rate against the raise, and then
the caller folds (loses the 2.5) while the opener plays the shove as it would against that player. Equities: equity2.npz (pair card removal). Solved per opener by fictitious play over 169 classes.
usage: python solve_6max_rj.py ITERS [stacks e.g. 12,13,...,40]  -> rj_6max.json"""
import sys, json, time, numpy as np
from hands import CLASSES
import os
M = 169; RAISE = float(os.environ.get("RJ_RAISE", "2.5"))              # open size (raise to, BB); RJ_RAISE=3 python solve_6max_rj.py ... -> rj_6max_r3.0.json
E = np.load("equity2.npz")["E"].astype(np.float64); C2 = np.load("equity2.npz")["C"].astype(np.float64)
comb = C2.sum(1) / C2.sum(); TOT = C2.sum(1)
POS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]; BLIND = {"SB": 0.5, "BB": 1.0}
POST = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]                              # post-flop order: earlier acts first (out of position)
RO = {True: 1.0, False: 0.9}; RC = {True: 0.85, False: 0.7}            # realization: the raiser (initiative) and the caller, in / out of position
def share(E_, r_me, r_opp): return E_ * r_me / (E_ * r_me + (1 - E_) * r_opp)
OPEN_SH = {ipq: share(E, RO[ipq], RC[not ipq]) for ipq in (True, False)}   # opener's pot share vs a caller; key: opener in position
CALL_SH = {ipq: share(E, RC[ipq], RO[not ipq]) for ipq in (True, False)}   # caller's pot share vs the opener; key: caller in position

def vs(M_, rng):
    """for each hand h: (weight, weighted value) of matrix M_[h, x] against range rng (card removal via C2)"""
    w = C2 @ rng; v = (C2 * M_) @ rng; return w, v

def solve(S, P, iters):
    p0 = POS.index(P); behind = POS[p0 + 1:]; m = len(behind)
    op = np.full((M, 3), 1 / 3)                                            # opener: fold / raise / shove
    rr = [np.full((M, 3), 1 / 3) for _ in range(m)]                        # responder j facing the raise: fold / call / re-shove
    rs = [np.full(M, 0.2) for _ in range(m)]                               # responder j facing an opening shove: call prob
    oc = [np.full(M, 0.3) for _ in range(m)]                               # opener facing j's re-shove: call prob
    ip = lambda a, b: POST.index(a) > POST.index(b)                        # does a act after b post-flop (in position)?
    for t in range(1, iters + 1):
        al = 1.0 / (t + 1); bo = -BLIND.get(P, 0)
        # ---------------- opener best response
        ev_raise = np.zeros(M); ev_shove = np.zeros(M); reach_r = np.ones(M); reach_s = np.ones(M)
        new_oc = []; psq = [float((rr[k][:, 2] * comb).sum()) for k in range(m)]   # each responder's overall re-shove rate
        vsh_all = []
        for j, q in enumerate(behind):
            dead = sum(BLIND.get(x, 0) for x in behind if x != q)              # blinds of the other players behind (they fold)
            wf, _ = vs(np.ones((M, M)), rr[j][:, 0]); wc, _ = vs(np.ones((M, M)), rr[j][:, 1]); wsh, esh = vs(E, rr[j][:, 2])
            pf_, pc_, ps_ = wf / TOT, wc / TOT, wsh / TOT
            wcc, sc = vs(OPEN_SH[ip(P, q)], rr[j][:, 1]); sh_call = np.divide(sc, wcc, out=np.zeros(M), where=wcc > 0)
            eq_sh = np.divide(esh, wsh, out=np.zeros(M), where=wsh > 0)
            v_call = sh_call * (2 * RAISE + dead) - RAISE
            v_vs_shove_call = eq_sh * (2 * S + dead) - S; v_vs_shove_fold = -RAISE
            new_oc.append((v_vs_shove_call > v_vs_shove_fold).astype(float))
            v_vs_shove = oc[j] * v_vs_shove_call + (1 - oc[j]) * v_vs_shove_fold; vsh_all.append(v_vs_shove)
            sq = 1 - np.prod([1 - psq[k] for k in range(j + 1, m)]) if j + 1 < m else 0.0
            v_sq = np.mean([vsh_all[j]], 0)                                    # squeezed: roughly as good as facing this re-shove
            ev_raise += reach_r * (pc_ * ((1 - sq) * v_call + sq * v_sq) + ps_ * v_vs_shove); reach_r = reach_r * pf_
            wca, eca = vs(E, rs[j]); pca = wca / TOT; eq = np.divide(eca, wca, out=np.zeros(M), where=wca > 0)
            ev_shove += reach_s * pca * (eq * (2 * S + dead) - S); reach_s = reach_s * (1 - pca)
        win_blinds = 1.5 - BLIND.get(P, 0)
        ev_raise += reach_r * win_blinds; ev_shove += reach_s * win_blinds
        ev = np.stack([np.full(M, bo), ev_raise, ev_shove], 1); br_op = np.zeros((M, 3)); br_op[np.arange(M), ev.argmax(1)] = 1
        # ---------------- responders
        new_rr = []; new_rs = []
        for j, q in enumerate(behind):
            sq = 1 - np.prod([1 - psq[k] for k in range(j + 1, m)]) if j + 1 < m else 0.0
            dead = sum(BLIND.get(x, 0) for x in behind if x != q)
            fold_v = -BLIND.get(q, 0)
            wc, sc = vs(CALL_SH[ip(q, P)], op[:, 1]); sh = np.divide(sc, wc, out=np.zeros(M), where=wc > 0)
            v_call = (1 - sq) * (sh * (2 * RAISE + dead) - RAISE) + sq * (-RAISE)
            # re-shove: the opener (raising range) calls with oc[j]
            w_r, _ = vs(np.ones((M, M)), op[:, 1]); w_call, e_call = vs(E, op[:, 1] * oc[j]); p_opcall = np.divide(w_call, w_r, out=np.zeros(M), where=w_r > 0)
            eq_c = np.divide(e_call, w_call, out=np.zeros(M), where=w_call > 0)
            v_shove = (1 - p_opcall) * (RAISE + dead) + p_opcall * (eq_c * (2 * S + dead) - S)
            evq = np.stack([np.full(M, fold_v), v_call, v_shove], 1); b = np.zeros((M, 3)); b[np.arange(M), evq.argmax(1)] = 1; new_rr.append(b)
            wsh, esh = vs(E, op[:, 2]); eq = np.divide(esh, wsh, out=np.zeros(M), where=wsh > 0)
            new_rs.append(((eq * (2 * S + dead) - S) > fold_v).astype(float))
        op = (1 - al) * op + al * br_op
        for j in range(m):
            rr[j] = (1 - al) * rr[j] + al * new_rr[j]; rs[j] = (1 - al) * rs[j] + al * new_rs[j]; oc[j] = (1 - al) * oc[j] + al * new_oc[j]
    return op, rr, rs, oc, behind

if __name__ == "__main__":
    iters = int(sys.argv[1]); grid = [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [float(s) for s in range(12, 41)]
    out = {"grid": grid, "classes": CLASSES, "raise_to": RAISE, "model": "6-max raise/re-shove/fold, chip EV, no antes, heads-up after the first non-fold",
           "open": {}, "vs_raise": {}, "vs_shove": {}, "opener_vs_reshove": {}}
    for S in grid:
        t0 = time.time(); msg = []
        for P in POS[:-1]:
            op, rr, rs, oc, behind = solve(S, P, iters)
            out["open"].setdefault(P, {})[str(S)] = [[round(float(v), 3) for v in r] for r in op]
            for j, q in enumerate(behind):
                out["vs_raise"].setdefault(f"{q}_vs_{P}", {})[str(S)] = [[round(float(v), 3) for v in r] for r in rr[j]]
                out["vs_shove"].setdefault(f"{q}_vs_{P}", {})[str(S)] = [round(float(v), 3) for v in rs[j]]
                out["opener_vs_reshove"].setdefault(f"{P}_vs_{q}", {})[str(S)] = [round(float(v), 3) for v in oc[j]]
            pr = (op * comb[:, None]).sum(0); msg.append(f"{P} fold {100*pr[0]:.0f}/raise {100*pr[1]:.0f}/shove {100*pr[2]:.0f}")
        print(f"S={S:g}: " + " | ".join(msg) + f" ({time.time()-t0:.0f}s)", flush=True)
        json.dump(out, open("rj_6max.json" if RAISE == 2.5 else f"rj_6max_r{RAISE:.1f}.json", "w"))
    print("DONE", flush=True)
