"""Pre-flop chart advice for a live Spin & Go spot (2 or 3 players, no antes).
advise(n, hero_pos, positions, start_stacks_bb, folded, pre_actions, hero_cards) -> dict or None
pre_actions: list of (pos, kind, amount_bb) with kind in fold/check/call/raise/allin."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
RANKS = "23456789TJQKA"
_D = {}
def data(name):
    if name not in _D:
        p = os.path.join(HERE, name); _D[name] = json.load(open(p)) if os.path.exists(p) else None
    return _D[name]

def hand_class(cards):
    c = cards.replace(",", " ").split()
    if len(c) != 2: return None
    a, b = c[0][0].upper(), c[1][0].upper(); sa, sb = c[0][1].lower(), c[1][1].lower()
    if a not in RANKS or b not in RANKS: return None
    if RANKS.index(a) < RANKS.index(b): a, b, sa, sb = b, a, sb, sa
    return a + a if a == b else a + b + ("s" if sa == sb else "o")

def nearest(keys, S):
    return min(keys, key=lambda k: abs(float(k) - S))

LABEL = {"fold": "fold", "raise": "min-raise to 2bb", "shove": "shove all-in", "call": "call", "check": "check"}

def advise(n, hero_pos, positions, start_stacks, folded, pre_actions, hero_cards):
    hc = hand_class(hero_cards or "")
    if hc is None or n not in (2, 3): return None
    hero = positions.index(hero_pos)
    others = [i for i in range(n) if i != hero and i not in folded]
    if not others: return None
    S = min(start_stacks[hero], max(start_stacks[i] for i in others))
    if S > 30.5: return {"covered": False, "why": f"effective stack {S:.1f}bb is deeper than the charts (30bb)"}
    seq = []
    for pos, kind, amt in pre_actions:
        k = kind
        if k == "raise" and amt is not None and amt >= 0.45 * start_stacks[positions.index(pos)]: k = "allin"
        if k == "allin" and amt is None: k = "call"          # all-in for less = call
        seq.append((pos, {"allin": "shove"}.get(k, k)))
    if any(k in ("call",) for p, k in seq) and not any(k in ("raise", "shove") for p, k in seq):
        return {"covered": False, "why": "limped pot: not in the charts"}
    key = tuple(f"{p}:{k}" for p, k in seq)
    if n == 3:
        rj = {(): "btn_open", ("BTN:fold",): "sb_open", ("BTN:fold", "SB:raise"): "bb_vs_sb_raise", ("BTN:fold", "SB:shove"): "bb_vs_sb_shove",
              ("BTN:fold", "SB:raise", "BB:shove"): "sb_vs_3bet", ("BTN:raise",): "sb_vs_btn_raise", ("BTN:raise", "SB:fold"): "bb_vs_btn_raise",
              ("BTN:raise", "SB:shove"): "bb_vs_sb_3bet", ("BTN:raise", "SB:fold", "BB:shove"): "btn_vs_bb_3bet", ("BTN:raise", "SB:shove", "BB:fold"): "btn_vs_sb_3bet",
              ("BTN:raise", "SB:shove", "BB:call"): "btn_vs_sb_3bet_bb_call", ("BTN:shove",): "sb_vs_btn_shove", ("BTN:shove", "SB:fold"): "bb_vs_btn_shove", ("BTN:shove", "SB:call"): "bb_vs_two_allins"}
        pf = {(): ("3h", "btn_push", ["fold", "shove"]), ("BTN:fold",): ("hu", "push", ["fold", "shove"]), ("BTN:fold", "SB:shove"): ("hu", "call", ["fold", "call"]),
              ("BTN:shove",): ("3h", "sb_call", ["fold", "call"]), ("BTN:shove", "SB:fold"): ("3h", "bb_call", ["fold", "call"]), ("BTN:shove", "SB:call"): ("3h", "bb_overcall", ["fold", "call"])}
        rjfile = "rj_3h.json"
    else:
        rj = {(): "sb_open", ("SB:raise",): "bb_vs_raise", ("SB:shove",): "bb_vs_shove", ("SB:raise", "BB:shove"): "sb_vs_3bet"}
        pf = {(): ("hu", "push", ["fold", "shove"]), ("SB:shove",): ("hu", "call", ["fold", "call"])}
        rjfile = "rj_hu.json"
    use_pf = S < 8 and key in pf
    if not use_pf and key in rj and data(rjfile):
        node = data(rjfile)["nodes"].get(rj[key])
        if node:
            sk = nearest(node["by_stack"].keys(), max(S, 8)); row = node["by_stack"][sk][data(rjfile)["classes"].index(hc)]
            probs = {a: p for a, p in zip(node["acts"], row)}; chart = f"{'3-handed' if n == 3 else 'heads-up'} raise/shove chart, {rj[key].replace('_', ' ')}, {float(sk):g}bb"
            return finish(probs, hc, S, chart)
    if key in pf:
        which, name, acts = pf[key]; d = data("3h_pushfold.json" if which == "3h" else "hu_pushfold.json")
        if d:
            tab = d[name]; sk = nearest(tab.keys(), S); p = tab[sk][d["classes"].index(hc)]
            probs = {acts[0]: round(1 - p, 3), acts[1]: p}
            return finish(probs, hc, S, f"{'3-handed' if which == '3h' else 'heads-up'} push/fold chart, {name.replace('_', ' ')}, {float(sk):g}bb")
    return {"covered": False, "why": "this line is not in the charts"}

def finish(probs, hc, S, chart):
    best = max(probs, key=probs.get)
    return {"covered": True, "hand": hc, "stack_bb": round(S, 1), "chart": chart, "probabilities": probs, "play": best, "text": LABEL.get(best, best), "freq": round(probs[best], 2)}

if __name__ == "__main__":
    print(advise(3, "BTN", ["SB", "BB", "BTN"], [12, 20, 15], set(), [], "Ah 7d"))
    print(advise(3, "SB", ["SB", "BB", "BTN"], [12, 20, 15], set(), [("BTN", "allin", 15)], "Kh Qd"))
    print(advise(2, "SB", ["BB", "SB"], [25, 22], set(), [], "9s 8s"))
    print(advise(2, "BB", ["BB", "SB"], [25, 5], set(), [("SB", "allin", 5)], "Qs 4d"))
