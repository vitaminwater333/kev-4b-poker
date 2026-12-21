"""Opponents and the model seat."""
import random, json, urllib.request, time
RANK = {r: i for i, r in enumerate("23456789TJQKA", 2)}
def hand_strength(cards):
    """Chen-style pre-flop score 0..20 for two cards like 'Ah Kd'."""
    a, b = cards.split(); r1, r2 = RANK[a[0]], RANK[b[0]]; hi, lo = max(r1, r2), min(r1, r2)
    base = {14: 10, 13: 8, 12: 7, 11: 6}.get(hi, hi / 2)
    if r1 == r2: return max(5, base * 2)
    s = base + (2 if a[1] == b[1] else 0); gap = hi - lo - 1
    s -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5); s += 1 if gap <= 1 and hi < 12 else 0
    return s
def made_hand(cards, board):
    """Crude post-flop strength: 0 nothing, 1 pair, 2 top pair/overpair, 3 two pair+, plus draw flag."""
    hc = cards.split(); bc = board.replace("|", " ").split()
    ranks = [RANK[c[0]] for c in bc]; mine = [RANK[c[0]] for c in hc]
    top = max(ranks) if ranks else 0; pairs = sum(1 for m in mine if m in ranks)
    strength = 0
    if mine[0] == mine[1]: strength = 3 if mine[0] in ranks else (2 if mine[0] > top else 1)
    if pairs >= 2: strength = max(strength, 3)
    elif pairs == 1: strength = max(strength, 2 if max(m for m in mine if m in ranks) == top else 1)
    suits = [c[1] for c in hc + bc]; flush_draw = any(suits.count(x) >= 4 for x in "shdc") and len(bc) < 5
    allr = sorted(set(ranks + mine)); straight_draw = any(sum(1 for x in range(lo, lo + 5) if x in allr) >= 4 for lo in range(2, 11)) and len(bc) < 5
    return strength, (flush_draw or straight_draw)
class Agent:
    name = "agent"; kind = "bot"
    def act(self, state, opts, hand): raise NotImplementedError
class RandomBot(Agent):
    name = "Random"; kind = "random"
    def act(self, state, opts, hand): return random.choice(opts), None
class CallingStation(Agent):
    name = "Station"; kind = "station"
    def act(self, state, opts, hand):
        for o in ("check", "Check", "call", "Call"):
            if o in opts: return o, None
        return opts[0], None
class TAGBot(Agent):
    """Tight-aggressive rule bot: opens strong hands, bets made hands, folds weak hands to aggression."""
    name = "TAG"; kind = "tag"
    def act(self, state, opts, hand):
        raise_opts = [o for o in opts if o.endswith("bb") or o.startswith(("Bet", "Raise")) or o == "allin"]
        check = next((o for o in opts if o.lower() == "check"), None); call = next((o for o in opts if o.lower() == "call"), None); fold = next((o for o in opts if o.lower() == "fold"), None)
        if state["street"] == "preflop":
            sc = hand_strength(state["hero_cards"]); raises = state["raises_so_far"]
            thresh_raise = {0: 9, 1: 13, 2: 16}.get(raises, 18); thresh_call = {0: 7, 1: 10, 2: 14}.get(raises, 17)
            if state["hero_position"] in ("BTN", "CO"): thresh_raise -= 1.5; thresh_call -= 1
            if sc >= thresh_raise and raise_opts: return raise_opts[0], None
            if sc >= thresh_call and call: return call, None
            if check: return check, None
            return fold or opts[0], None
        strength, draw = made_hand(state["hero_cards"], state.get("board", ""))
        facing = fold is not None
        if strength >= 2:
            return (raise_opts[0] if raise_opts and (strength >= 3 or not facing) else (call or check or opts[0])), None
        if strength == 1 or draw:
            return (call if facing else check) or opts[0], None
        if not facing and random.random() < 0.25 and raise_opts: return raise_opts[0], None   # occasional bluff
        return (check or fold or opts[0]), None
class ModelAgent(Agent):
    """The fine-tuned Kev-4B, served at 127.0.0.1:8009 through the tunnel."""
    kind = "model"
    INS = "You are playing 6-max No Limit Texas Hold'em (100 big-blind stacks, blinds 0.5/1). Choose the game-theory-optimal action for the hero."
    def __init__(self, name="Kev-4B", url="http://127.0.0.1:8009"): self.name, self.url = name, url; self.errors = 0
    def act(self, state, opts, hand):
        body = json.dumps({"state": state, "model": "kev-latest", "questions": {"action": {"type": "choice", "instructions": self.INS, "criteria": {o: None for o in opts}}}}).encode()
        try:
            req = urllib.request.Request(self.url + "/v1/systemone", data=body, headers={"content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as r: a = json.loads(r.read())["answers"]["action"]
            return a["choice"], {"probabilities": a["probabilities"], "confidence": a.get("confidence")}
        except Exception as e:
            self.errors += 1
            fb = next((o for o in opts if o.lower() in ("check", "call")), opts[0]); return fb, {"probabilities": {}, "error": str(e)[:80]}
class StackAwareAgent(ModelAgent):
    """kev4b-merged: the stack-aware 6-max instruction with the hand's real effective stack (hero vs the biggest other stack still in),
    capped at 100 BB (the deepest it was trained on), and state.effective_stack_bb, exactly as in its training data."""
    kind = "model"
    def act(self, state, opts, hand):
        try:
            s = hand.s; i = s.actor_index; st = list(s.starting_stacks)
            others = [st[j] for j in range(len(st)) if j != i and s.statuses[j]]
            S = round(min(st[i], max(others)) if others else st[i], 1); S = min(S, 100.0)
        except Exception: S = 100.0
        state = dict(state); state["effective_stack_bb"] = S
        self.INS = ("You are playing 6-max No Limit Texas Hold'em (cash game, blinds 0.5/1). The effective stack is %g big blinds. "
                    "Choose the game-theory-optimal action for the hero." % S)
        return ModelAgent.act(self, state, opts, hand)
class SeatsAwareAgent(StackAwareAgent):
    """kev4b-merged3: as StackAwareAgent, plus every seat's stack before the flop (state.stacks_bb by position, each capped at 100 BB),
    exactly as in its per-seat-stack training data. After the flop it gets the same input as kev4b-merged (it was not trained on stacks there)."""
    def act(self, state, opts, hand):
        if state.get("street") == "preflop":
            try:
                st = list(hand.s.starting_stacks); state = dict(state)
                state["stacks_bb"] = {q: round(min(float(st[hand.POS.index(q)]), 100.0), 1) for q in ("UTG", "HJ", "CO", "BTN", "SB", "BB") if q in hand.POS}   # training order
            except Exception: pass
        return StackAwareAgent.act(self, state, opts, hand)

class NoisyModelAgent(ModelAgent):
    """A human-like regular: samples from the model's probabilities with a temperature, so it agrees with the solver
    about 79% (T=1.5), 74% (T=2.0) or 68% (T=3.0) of the time, measured on the PokerBench test spots."""
    def __init__(self, kind, temperature, label):
        super().__init__(name=label); self.kind = kind; self.T = temperature
    def act(self, state, opts, hand):
        import math
        choice, detail = super().act(state, opts, hand)
        p = (detail or {}).get("probabilities") or {}
        if not p: return choice, None
        ks = list(p); z = [math.log(max(p[k], 1e-6)) / self.T for k in ks]; m = max(z); w = [math.exp(x - m) for x in z]; r = random.random() * sum(w)
        for k, x in zip(ks, w):
            r -= x
            if r <= 0: return k, None
        return ks[-1], None
def make(kind):
    if kind == "reg80": return NoisyModelAgent("reg80", 1.5, "Reg80")
    if kind == "reg75": return NoisyModelAgent("reg75", 2.0, "Reg75")
    if kind == "rec68": return NoisyModelAgent("rec68", 3.0, "Rec68")
    return {"random": RandomBot, "station": CallingStation, "tag": TAGBot, "model": ModelAgent}[kind]()
