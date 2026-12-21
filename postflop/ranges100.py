"""100 BB 6-max pre-flop ranges from kev4b-full (trained on PokerBench 100 BB solver data), asked in exactly the PokerBench pre-flop format.
For each of the 169 hand classes (one representative combo) it asks: first-in open frequency per position; a defender's call / 3-bet
frequency facing each open (everyone else folded); the opener's call frequency facing a 3-bet. Writes ranges100.json.
usage (on the pod): python ranges100.py [url http://127.0.0.1:8011] [threads 4]"""
import json, sys, os, urllib.request, concurrent.futures as cf
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "charts"))
from hands import CLASSES
URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011") + "/v1/systemone"; TH = int(sys.argv[2]) if len(sys.argv) > 2 else 4
INS = "You are playing 6-max No Limit Texas Hold'em (100 big-blind stacks, blinds 0.5/1). Choose the game-theory-optimal action for the hero."
OPEN = {"UTG": 2.0, "HJ": 2.0, "CO": 2.3, "BTN": 2.5, "SB": 3.0}                    # PokerBench first-in sizes
BLIND = {"SB": 0.5, "BB": 1.0}
def fmt(x): x = round(float(x), 1); return f"{x:.1f}"
def three_bet(P, Q):                                                             # PokerBench-like 3-bet sizes
    o = OPEN[P]
    if Q in ("SB", "BB"): return {2.0: 12.0, 2.3: 11.5, 2.5: 11.0, 3.0: 10.0}[o]
    return round(3.25 * o * 2) / 2
def four_bet(t): return round(2.1 * t * 2) / 2
def combo(c):
    r1, r2 = c[0], c[1]
    if len(c) == 2: return f"{r1}h {r2}d"
    return f"{r1}s {r2}s" if c[2] == "s" else f"{r1}h {r2}d"
def ask(state, opts):
    body = json.dumps({"state": state, "model": "kev-latest", "questions": {"action": {"type": "choice", "instructions": INS, "criteria": {o: None for o in opts}}}}).encode()
    for _ in range(3):
        try:
            req = urllib.request.Request(URL, data=body, headers={"content-type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=60).read())["answers"]["action"]["probabilities"]
        except Exception as e: err = e
    raise err
def st(hero, cards, line, pot, players, raises):
    return {"street": "preflop", "hero_position": hero, "hero_cards": cards, "action_so_far": line or "no action yet", "pot_bb": round(pot, 1), "players_still_in": players, "raises_so_far": raises}

def queries():
    Q = []
    for P, o in OPEN.items():
        opts = [fmt(o) + "bb", "call", "fold"] if P == "SB" else [fmt(o) + "bb", "fold"]
        Q.append((("open", P), lambda c, P=P, opts=opts: (st(P, combo(c), "", 1.5, 1, 0), opts), fmt(OPEN[P]) + "bb"))
    PAIRS = [("UTG", "BB"), ("HJ", "BB"), ("CO", "BB"), ("BTN", "BB"), ("SB", "BB"), ("UTG", "BTN"), ("HJ", "BTN"), ("CO", "BTN"), ("UTG", "CO"), ("HJ", "CO"), ("BTN", "SB")]
    for P, D in PAIRS:
        o = OPEN[P]; t = three_bet(P, D); opts = ["call", fmt(t) + "bb", "fold"]
        Q.append((("defend", P, D), lambda c, P=P, D=D, o=o, opts=opts: (st(D, combo(c), f"{P} raises to {fmt(o)}bb", 1.5 + o - (BLIND.get(P, 0)), 2, 1), opts), None))
    for P, D in (("BTN", "BB"), ("BTN", "SB"), ("CO", "BTN")):
        o = OPEN[P]; t = three_bet(P, D); f4 = four_bet(t); dead = 1.5 - BLIND.get(P, 0) - BLIND.get(D, 0)
        opts = [fmt(f4) + "bb", "call", "fold"]
        Q.append((("vs3bet", P, D), lambda c, P=P, D=D, o=o, t=t, opts=opts, dead=dead: (st(P, combo(c), f"{P} raises to {fmt(o)}bb, {D} raises to {fmt(t)}bb", o + t + dead, 2, 2), opts), None))
    return Q

if __name__ == "__main__":
    out = {"classes": CLASSES, "open_size": OPEN, "three_bet": {}, "four_bet": {}, "open": {}, "defend": {}, "vs3bet": {}}
    jobs = []
    for key, mk, _ in queries():
        for i, c in enumerate(CLASSES): jobs.append((key, i, *mk(c)))
    res = {}
    with cf.ThreadPoolExecutor(TH) as ex:
        futs = {ex.submit(ask, s, o): (k, i, o) for k, i, s, o in jobs}
        for n, f in enumerate(cf.as_completed(futs)):
            k, i, o = futs[f]; res[(k, i)] = (o, f.result())
            if n % 500 == 0: print(n, "/", len(jobs), flush=True)
    for key, mk, _ in queries():
        rows = []
        for i in range(len(CLASSES)):
            o, p = res[(key, i)]; rows.append({a: round(float(p.get(a, 0)), 4) for a in o})
        if key[0] == "open": out["open"][key[1]] = rows
        elif key[0] == "defend":
            out["defend"][f"{key[2]}_vs_{key[1]}"] = rows; out["three_bet"][f"{key[2]}_vs_{key[1]}"] = three_bet(key[1], key[2])
        else:
            out["vs3bet"][f"{key[1]}_vs_{key[2]}"] = rows; out["four_bet"][f"{key[1]}_vs_{key[2]}"] = four_bet(three_bet(key[1], key[2]))
    json.dump(out, open("ranges100.json.tmp", "w")); os.replace("ranges100.json.tmp", "ranges100.json"); print("wrote ranges100.json")
