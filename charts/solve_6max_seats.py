"""6-max raise / re-shove / fold with a stack per seat: the same model as solve_6max_rj.py (chip EV, blinds 0.5/1, no antes, heads-up
after the first player who does not fold, raiser realizes more than the caller, cold calls can be squeezed), but every seat has its own
stack, so each opener-responder pair plays for its own effective stack min(S_opener, S_responder).
Each worker draws random table layouts (stacks per seat, open size 2 / 2.5 / 3 / 4 BB), solves every opener, and writes training spots
straight away (state.stacks_bb = every seat's stack, effective_stack_bb = the hero's effective stack against the players still in).
usage: python solve_6max_seats.py SEED N_LAYOUTS OUT.jsonl [iters 300]   ("eval" in OUT: labels are the main play, true hand mix)"""
import sys, json, random, numpy as np
from hands import COMBOS
import solve_6max_rj as B
POS, BLIND, POST, E, comb, TOT, vs, OPEN_SH, CALL_SH, M = B.POS, B.BLIND, B.POST, B.E, B.comb, B.TOT, B.vs, B.OPEN_SH, B.CALL_SH, B.M
SIZES = [2.0, 2.5, 3.0, 4.0]; MIN_OPEN_STACK = 10.0

def solve(stk, P, iters, R):
    p0 = POS.index(P); behind = POS[p0 + 1:]; m = len(behind); SP = stk[P]; EF = [min(SP, stk[q]) for q in behind]
    op = np.full((M, 3), 1 / 3); rr = [np.full((M, 3), 1 / 3) for _ in range(m)]; rs = [np.full(M, 0.2) for _ in range(m)]; oc = [np.full(M, 0.3) for _ in range(m)]
    ip = lambda a, b: POST.index(a) > POST.index(b)
    for t in range(1, iters + 1):
        al = 1.0 / (t + 1); ev_raise = np.zeros(M); ev_shove = np.zeros(M); reach_r = np.ones(M); reach_s = np.ones(M); new_oc = []
        psq = [float((rr[k][:, 2] * comb).sum()) for k in range(m)]
        for j, q in enumerate(behind):
            S = EF[j]; dead = sum(BLIND.get(x, 0) for x in behind if x != q)
            wf, _ = vs(np.ones((M, M)), rr[j][:, 0]); wc, _ = vs(np.ones((M, M)), rr[j][:, 1]); wsh, esh = vs(E, rr[j][:, 2])
            pf_, pc_, ps_ = wf / TOT, wc / TOT, wsh / TOT
            wcc, sc = vs(OPEN_SH[ip(P, q)], rr[j][:, 1]); sh_call = np.divide(sc, wcc, out=np.zeros(M), where=wcc > 0)
            eq_sh = np.divide(esh, wsh, out=np.zeros(M), where=wsh > 0)
            v_call = sh_call * (2 * R + dead) - R
            v_sc = eq_sh * (2 * S + dead) - S; new_oc.append((v_sc > -R).astype(float)); v_vs_shove = oc[j] * v_sc + (1 - oc[j]) * (-R)
            sq = 1 - np.prod([1 - psq[k] for k in range(j + 1, m)]) if j + 1 < m else 0.0
            ev_raise += reach_r * (pc_ * ((1 - sq) * v_call + sq * v_vs_shove) + ps_ * v_vs_shove); reach_r = reach_r * pf_
            wca, eca = vs(E, rs[j]); pca = wca / TOT; eq = np.divide(eca, wca, out=np.zeros(M), where=wca > 0)
            ev_shove += reach_s * pca * (eq * (2 * S + dead) - S); reach_s = reach_s * (1 - pca)
        win = 1.5 - BLIND.get(P, 0); ev_raise += reach_r * win; ev_shove += reach_s * win
        ev = np.stack([np.full(M, -BLIND.get(P, 0)), ev_raise, ev_shove], 1); br = np.zeros((M, 3)); br[np.arange(M), ev.argmax(1)] = 1
        new_rr = []; new_rs = []
        for j, q in enumerate(behind):
            S = EF[j]; dead = sum(BLIND.get(x, 0) for x in behind if x != q); fold_v = -BLIND.get(q, 0)
            sq = 1 - np.prod([1 - psq[k] for k in range(j + 1, m)]) if j + 1 < m else 0.0
            wc, sc = vs(CALL_SH[ip(q, P)], op[:, 1]); sh = np.divide(sc, wc, out=np.zeros(M), where=wc > 0)
            v_call = (1 - sq) * (sh * (2 * R + dead) - R) + sq * (-R)
            w_r, _ = vs(np.ones((M, M)), op[:, 1]); w_c, e_c = vs(E, op[:, 1] * oc[j]); p_oc = np.divide(w_c, w_r, out=np.zeros(M), where=w_r > 0)
            eq_c = np.divide(e_c, w_c, out=np.zeros(M), where=w_c > 0)
            v_shove = (1 - p_oc) * (R + dead) + p_oc * (eq_c * (2 * S + dead) - S)
            evq = np.stack([np.full(M, fold_v), v_call, v_shove], 1); b = np.zeros((M, 3)); b[np.arange(M), evq.argmax(1)] = 1; new_rr.append(b)
            wsh, esh = vs(E, op[:, 2]); eq = np.divide(esh, wsh, out=np.zeros(M), where=wsh > 0)
            new_rs.append(((eq * (2 * S + dead) - S) > fold_v).astype(float))
        op = (1 - al) * op + al * br
        for j in range(m):
            rr[j] = (1 - al) * rr[j] + al * new_rr[j]; rs[j] = (1 - al) * rs[j] + al * new_rs[j]; oc[j] = (1 - al) * oc[j] + al * new_oc[j]
    return op, rr, rs, oc, behind

def layout(rng):
    stk = {}
    for p in POS:
        u = rng.random(); s = rng.uniform(5, 12) if u < 0.2 else rng.uniform(12, 40) if u < 0.75 else rng.uniform(40, 100)
        stk[p] = round(s * 2) / 2
    return stk, rng.choice(SIZES)

def instr(S):
    return (f"You are playing 6-max No Limit Texas Hold'em (cash game, blinds 0.5/1). The effective stack is {S:g} big blinds. "
            f"Choose the game-theory-optimal action for the hero.")

def eff(stk, hero, alive):
    o = [stk[x] for x in alive if x != hero]; return min(stk[hero], max(o)) if o else stk[hero]

def spots(rng, stk, R, P, sol, evalmode):
    op, rr, rs, oc, behind = sol; out = []; i0 = POS.index(P); fo = lambda a, b: [f"{x} folds" for x in POS[a:b]]
    def emit(kind, hero, toks, alive, opts, probs, pot, raises, w, node):
        h = rng.choices(range(169), weights=w)[0]; p = {k: float(v) for k, v in probs(h).items()}
        if sum(p.values()) <= 0: return
        if not evalmode and p.get("fold", 0) > 0.99 and rng.random() < 0.5: return
        cards = rng.choice(COMBOS[h]); S = eff(stk, hero, alive)
        label = max(p, key=p.get) if evalmode else rng.choices(list(p), weights=list(p.values()))[0]
        st = {"street": "preflop", "hero_position": hero, "hero_cards": f"{cards[0]} {cards[1]}", "action_so_far": ", ".join(toks) if toks else "no action yet",
              "pot_bb": round(pot, 1), "players_still_in": len(alive), "raises_so_far": raises, "effective_stack_bb": S, "stacks_bb": {x: stk[x] for x in POS}}
        out.append({"state": st, "questions": {"action": {"type": "choice", "instructions": instr(S), "criteria": {o: None for o in opts}, "label": label, "src": "seats_charts"}},
                    "meta": {"node": node, "open_size": R, "players": 6, "chart_probs": {o: round(v, 3) for o, v in p.items()}}})
    w0 = comb if evalmode else 0.5 * comb + 0.5 / 169; rs_ = f"{R:g}"
    emit("open", P, fo(0, i0), POS[i0:], ["fold", f"{R:.1f}bb", "allin"], lambda h: dict(zip(["fold", f"{R:.1f}bb", "allin"], op[h])), 1.5, 0, w0, f"open_{P}")
    for j, q in enumerate(behind):
        iq = POS.index(q); alive = [P] + POS[iq:]
        toks = fo(0, i0) + [f"{P} raises to {rs_}bb"] + fo(i0 + 1, iq)
        emit("vs_raise", q, toks, alive, ["fold", "call", "allin"], lambda h, j=j: dict(zip(["fold", "call", "allin"], rr[j][h])), 1.5 - BLIND.get(P, 0) + R, 1, w0, f"raise_{q}_vs_{P}")
        if rng.random() < 0.5:
            toks = fo(0, i0) + [f"{P} goes all-in"] + fo(i0 + 1, iq)
            emit("vs_shove", q, toks, alive, ["fold", "call"], lambda h, j=j: {"fold": 1 - rs[j][h], "call": rs[j][h]}, 1.5 - BLIND.get(P, 0) + stk[P], 1, w0, f"shove_{q}_vs_{P}")
        if rng.random() < 0.5:
            wr = w0 * op[:, 1]
            if wr.sum() > 0:
                toks = fo(0, i0) + [f"{P} raises to {rs_}bb"] + fo(i0 + 1, iq) + [f"{q} goes all-in"] + fo(iq + 1, 6)
                emit("reshove", P, toks, [P, q], ["fold", "call"], lambda h, j=j: {"fold": 1 - oc[j][h], "call": oc[j][h]},
                     1.5 - BLIND.get(P, 0) - BLIND.get(q, 0) + R + min(stk[q], stk[P]), 2, wr, f"reshove_{P}_vs_{q}")
    return out

if __name__ == "__main__":
    seed, n, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; iters = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    rng = random.Random(seed); evalmode = "eval" in OUT; k = 0
    with open(OUT, "w") as f:
        for li in range(n):
            stk, R = layout(rng)
            for P in POS[:-1]:
                if stk[P] < MIN_OPEN_STACK: continue
                for r in spots(rng, stk, R, P, solve(stk, P, iters, R), evalmode): f.write(json.dumps(r) + "\n"); k += 1
            f.flush(); print(f"layout {li + 1}/{n} spots {k}", flush=True)
    print("SEATS_DONE", k, flush=True)
