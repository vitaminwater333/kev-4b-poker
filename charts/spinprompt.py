"""Build kev4b-spin pre-flop prompts exactly as in its training data (make_spin_data.py)."""
MAX_STACK = 35.0

def instruction(n, S):
    table = "a 3-handed" if n == 3 else "a heads-up"
    return (f"You are playing {table} Spin & Go (No Limit Texas Hold'em tournament, winner takes all, no antes, blinds 0.5/1). "
            f"The effective stack is {S:g} big blinds. Choose the game-theory-optimal action for the hero.")

def effective(hero, start_stacks, alive_others):
    others = [start_stacks[i] for i in alive_others]
    return round(min(start_stacks[hero], max(others)), 1) if others else None

def options(facing_shove, raised, facing, S):
    """None when the spot is outside what kev4b-spin was trained on (e.g. big blind after a limp)."""
    if facing_shove: return ["fold", "call"]
    if raised: return ["fold", "call", "allin"]
    if not facing: return None
    return ["fold", "call", "2.0bb", "allin"] if S >= 8 else ["fold", "call", "allin"]

def applies(n, S):
    return n in (2, 3) and S is not None and S <= MAX_STACK

TEXT = {"fold": "fold", "call": "call", "2.0bb": "min-raise to 2bb", "allin": "shove all-in", "check": "check"}
