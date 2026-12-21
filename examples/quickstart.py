"""Ask kev-4b-poker for one pre-flop and one post-flop decision.

Run inside the Kev repo (https://github.com/jaredpalmer/kev, `uv sync`), or set KEV_DIR to it:
    uv run python /path/to/kev-4b-poker/examples/quickstart.py --model vitaminwater333/kev-4b-poker [--device cuda]
"""
import argparse, os, sys
if os.environ.get("KEV_DIR"): sys.path.insert(0, os.environ["KEV_DIR"])
from kev.predictors import LocalPredictor

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="Hugging Face id or local folder of kev-4b-poker or kev-4b-pokerbench")
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
pred = LocalPredictor(a.model, a.device)

def ask(spot):
    q = spot["questions"]["action"]
    q.setdefault("label", next(iter(q["criteria"])))   # Kev's loader requires a label and a source; they do not affect the prediction
    q.setdefault("src", "poker")
    probs = pred(spot)["probabilities"]["action"]
    return ", ".join(f"{o} {p:.2f}" for o, p in sorted(probs.items(), key=lambda kv: -kv[1]))

def cash(stack):
    return (f"You are playing 6-max No Limit Texas Hold'em (cash game, blinds 0.5/1). The effective stack is {stack} big blinds. "
            "Choose the game-theory-optimal action for the hero.")

# Pre-flop, 18 bb effective, folded to the button
pre = {"state": {"street": "preflop", "hero_position": "BTN", "hero_cards": "As 9d",
                 "action_so_far": "UTG folds, HJ folds, CO folds", "pot_bb": 1.5, "players_still_in": 3,
                 "raises_so_far": 0, "effective_stack_bb": 18.0},
       "questions": {"action": {"type": "choice", "instructions": cash(18.0),
                                "criteria": {"fold": None, "2.5bb": None, "allin": None}}}}
print("pre-flop :", ask(pre))

# Flop, 100 bb, facing a check in position after a button open called by the big blind
post = {"state": {"street": "Flop", "hero_position": "IP (in position)", "hero_cards": "Kh Qh", "board": "Kd 7c 2s",
                  "preflop_action": "UTG folds, HJ folds, CO folds, BTN raises to 2.5bb, SB folds, BB calls",
                  "preflop_aggressor": "IP", "postflop_action": "OOP check", "pot": 5.5, "effective_stack_bb": 97.5},
        "questions": {"action": {"type": "choice", "instructions": cash(100),
                                 "criteria": {"Check": None, "Bet 2": None, "Bet 4": None, "Bet all-in": None}}}}
print("post-flop:", ask(post))
