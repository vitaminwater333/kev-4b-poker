"""Solver results -> desk Spin & Go (3-handed) post-flop training records (convert.py with Spin wording and pre-flop line).
usage: python convert.py JOBS.jsonl RESULTS_GLOB OUT.jsonl [per_node 5] [seed]   ("eval" in OUT: label = solver's main play, 2 hands per node)"""
import glob, json, random, sys
JOBS, RES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
PER = int(sys.argv[4]) if len(sys.argv) > 4 else 5; rng = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 11); EVAL = "eval" in OUT
POS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]; RANKS = "23456789TJQKA"

def fmt(x):
    x = round(float(x), 1); return str(int(x)) if x == int(x) else str(x)

def hi_first(c):                                   # "4cAc" -> "Ac 4c"
    a, b = c[:2], c[2:]
    return f"{a} {b}" if RANKS.index(a[0]) >= RANKS.index(b[0]) else f"{b} {a}"

def preflop_text(P, Q):                            # 3-handed Spin mapped to 6-max seat names, as the desk writes it
    return {"BTN": "UTG folds, HJ folds, CO folds, BTN raises to 2bb, SB folds, BB calls",
            "SB": "UTG folds, HJ folds, CO folds, BTN folds, SB raises to 2bb, BB calls"}[P]

def history(path, start_player="OOP"):
    """Solver path -> 'OOP check, IP bet 4, ...' (street to-amounts in BB, like the desk)."""
    out = []; who = "OOP"
    for a in path:
        kind, amt = a[0], a[1]
        if kind == "deal": out.append(f"[{amt} is dealt]"); who = "OOP"; continue
        if kind in ("bet", "raise", "allin"): out.append(f"{who} {kind} {fmt(amt / 10)}")
        else: out.append(f"{who} {kind}")
        who = "IP" if who == "OOP" else "OOP"
    return ", ".join(out) if out else "no postflop action yet"

def menu(actions, facing):
    labs = []
    for kind, amt in actions:
        if kind == "fold": labs.append("Fold")
        elif kind == "check": labs.append("Check")
        elif kind == "call": labs.append("Call")
        elif kind == "bet": labs.append(f"Bet {max(1, round(amt / 10))}")
        elif kind == "raise": labs.append(f"Raise {max(1, round(amt / 10))}")
        elif kind == "allin": labs.append("Raise all-in" if facing else "Bet all-in")
        else: labs.append(None)
    return labs

def main():
    jobs = {json.loads(l)["id"]: json.loads(l) for l in open(JOBS)}
    n = 0; skipped = 0
    with open(OUT, "w") as fo:
        for f in sorted(glob.glob(RES)):
            for l in open(f):
                try: r = json.loads(l)
                except Exception: continue
                if "error" in r or r.get("id") not in jobs: skipped += 1; continue
                j = jobs[r["id"]]; S = j["S"]; eff = j["eff_stack"]; pot0 = j["pot"]
                opener_lab = "OOP" if j["oop"] == j["opener"] else "IP"
                for nd in r["nodes"]:
                    tb = nd["bets_total"]; p = 0 if nd["player"] == "OOP" else 1; facing = max(tb) > tb[p]
                    labs = menu([tuple(a) for a in nd["actions"]], facing)
                    if None in labs or len(set(labs)) != len(labs) or len(labs) < 2: skipped += 1; continue
                    board = nd["board"]; b = " ".join(board[:3]) + (" | " + board[3] if len(board) > 3 else "")
                    street = "Flop" if len(board) == 3 else "Turn"
                    hands = list(nd["hands"]); rng.shuffle(hands); kept = 0
                    for h in hands:
                        if kept >= (2 if EVAL else PER): break
                        pr = dict(zip(labs, h["probs"])); tot = sum(pr.values())
                        if tot <= 0: continue
                        pr = {k: v / tot for k, v in pr.items()}
                        if not EVAL and pr.get("Fold", 0) > 0.99 and rng.random() < 0.5: continue
                        label = max(pr, key=pr.get) if EVAL else rng.choices(list(pr), weights=list(pr.values()))[0]
                        st = {"street": street, "hero_position": "IP (in position)" if p else "OOP (out of position)", "hero_cards": hi_first(h["cards"]),
                              "board": b, "preflop_action": preflop_text(j["opener"], j["caller"]), "preflop_aggressor": opener_lab,
                              "postflop_action": history(nd["path"]), "pot": round((pot0 + tb[0] + tb[1]) / 10, 1), "effective_stack_bb": round((eff - max(tb)) / 10, 1)}
                        rec = {"state": st, "questions": {"action": {"type": "choice",
                               "instructions": f"You are playing a 3-handed Spin & Go (No Limit Texas Hold'em tournament, winner takes all, no antes, blinds 0.5/1). The effective stack is {S:g} big blinds. Choose the game-theory-optimal action for the hero.",
                               "criteria": {o: None for o in labs}, "label": label, "src": "spin_postflop_solver"}},
                               "meta": {"scenario": f"{j['opener']}_vs_{j['caller']}", "S": S, "node": nd["node"], "solver_probs": {k: round(v, 3) for k, v in pr.items()}, "job": r["id"]}}
                        fo.write(json.dumps(rec) + "\n"); kept += 1; n += 1
    print("wrote", n, "records to", OUT, "| skipped", skipped)

if __name__ == "__main__":
    main()
