"""PokerBench CSV -> training/eval files for Kev and Laya.
state = structured, human-readable description of the spot; options = available_moves (exact strings); label = correct_decision.
usage: python make_poker.py --csv data/postflop_10k_test_set_game_scenario_information.csv --out data/test_postflop.jsonl [--val 0.05 --seed 42]
"""
import argparse, csv, json, ast, random, hashlib, os, re
INS = "You are playing 6-max No Limit Texas Hold'em (100 big-blind stacks, blinds 0.5/1). Choose the game-theory-optimal action for the hero."
POS = {"OOP": "out of position", "IP": "in position"}
def card(c): return c[0].upper() + c[1].lower()
def cards(s): return " ".join(card(s[i:i+2]) for i in range(0, len(s), 2)) if s else ""
def preflop_line(s):
    if not s: return "no action yet"
    toks = s.split("/"); out = []
    for i in range(0, len(toks) - 1, 2):
        pos, act = toks[i], toks[i+1]
        act = {"call": "calls", "fold": "folds", "allin": "goes all-in", "check": "checks"}.get(act, f"raises to {act}")
        out.append(f"{pos} {act}")
    return ", ".join(out)
def postflop_line(s, flop, turn, river):
    if not s: return "no postflop action yet"
    toks = s.split("/"); out = []; i = 0
    while i < len(toks):
        t = toks[i]
        if t in ("dealcards", "dealcard"):
            c = toks[i+1] if i + 1 < len(toks) else ""; out.append(f"[{cards(c)} is dealt]"); i += 2; continue
        m = re.match(r"(OOP|IP)_(CHECK|CALL|FOLD|BET|RAISE|ALLIN)(?:_(\d+))?", t)
        if m:
            who, act, amt = m[1], m[2].lower(), m[3]
            out.append(f"{who} {act}" + (f" {amt}" if amt else ""))
        else: out.append(t)
        i += 1
    return ", ".join(out)
def build(row):
    if "hero_pos" in row:   # preflop
        state = {"street": "preflop", "hero_position": row["hero_pos"], "hero_cards": cards(row["hero_holding"]),
                 "action_so_far": preflop_line(row["prev_line"]), "pot_bb": float(row["pot_size"]),
                 "players_still_in": int(row["num_players"]), "raises_so_far": int(row["num_bets"])}
    else:
        board = " | ".join(x for x in (cards(row["board_flop"]), cards(row["board_turn"]), cards(row["board_river"])) if x)
        state = {"street": row["evaluation_at"], "hero_position": f'{row["hero_position"]} ({POS.get(row["hero_position"], "")})',
                 "hero_cards": cards(row["holding"]), "board": board, "preflop_action": preflop_line(row["preflop_action"]),
                 "preflop_aggressor": row["aggressor_position"], "postflop_action": postflop_line(row["postflop_action"], row["board_flop"], row["board_turn"], row["board_river"]),
                 "pot": float(row["pot_size"])}
    opts = ast.literal_eval(row["available_moves"]); label = row["correct_decision"]
    return state, [str(o) for o in opts], label
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--val", type=float, default=0.0); ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv))); random.Random(a.seed).shuffle(rows) if a.val else None
    nval = int(len(rows) * a.val); splits = {"val": rows[:nval], "train": rows[nval:]} if a.val else {"": rows}
    bad = 0; card_info = {}
    for split, rs in splits.items():
        out = a.out if not split else a.out.replace(".jsonl", f"_{split}.jsonl")
        with open(out, "w") as fk, open(out.replace(".jsonl", ".laya.jsonl"), "w") as fl:
            n = 0
            for r in rs:
                state, opts, label = build(r)
                if label not in opts: bad += 1; continue
                fk.write(json.dumps({"state": state, "questions": {"action": {"type": "choice", "instructions": INS, "criteria": {o: None for o in opts}, "label": label, "src": "pokerbench"}}}) + "\n")
                fl.write(json.dumps({"state": state, "options": opts, "label": label}) + "\n"); n += 1
        card_info[out] = {"n": n, "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()[:16]}
    print(json.dumps({"source": a.csv, "dropped_label_not_in_options": bad, "files": card_info, "instructions": INS}, indent=1))
