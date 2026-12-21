import os
"""6-max No Limit Hold'em hand runner on PokerKit, with a converter that renders the live hand as a PokerBench-style spot.
Seats: 0 SB, 1 BB, 2 UTG, 3 HJ, 4 CO, 5 BTN. Stacks 100 bb, blinds 0.5/1, no rake."""
import random, time, warnings
warnings.filterwarnings("ignore", category=UserWarning)
from pokerkit import NoLimitTexasHoldem, Automation, Mode
POS6 = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]; POS3 = ["SB", "BB", "BTN"]; POS = POS6
POSTFLOP_ORDER = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]   # who acts first post-flop
AUTO = (Automation.ANTE_POSTING, Automation.BET_COLLECTION, Automation.BLIND_OR_STRADDLE_POSTING, Automation.CARD_BURNING, Automation.RUNOUT_COUNT_SELECTION,
        Automation.HOLE_CARDS_SHOWING_OR_MUCKING, Automation.HAND_KILLING, Automation.CHIPS_PUSHING, Automation.CHIPS_PULLING)
RANKS = "23456789TJQKA"; SUITS = "shdc"
def fresh_deck(rng): d = [r + s for r in RANKS for s in SUITS]; rng.shuffle(d); return d
def fmt(x):
    x = round(float(x), 1); return str(int(x)) if x == int(x) else str(x)
def cardstr(c): s = str(c); return s[s.index("(") + 1:s.index(")")] if "(" in s else s.strip("[]")

_RK = "23456789TJQKA"
def hi_first(cards):
    """Hole cards with the higher rank first, as in every PokerBench / kev4b-spin training example (the models misread the other order)."""
    c = cards.split()
    if len(c) == 2 and c[0][:1].upper() in _RK and c[1][:1].upper() in _RK and _RK.index(c[1][0].upper()) > _RK.index(c[0][0].upper()): c = [c[1], c[0]]
    return " ".join(c)

class Hand:
    """One hand. agents: list of 6 objects with .name, .kind and .act(spot, hand_ctx) -> option string."""
    def __init__(self, agents, deck, hand_no, rotation, seats=6, stacks=None):
        self.agents, self.deck, self.hand_no, self.rotation, self.n = agents, deck, hand_no, rotation, seats
        self.POS = POS6 if seats == 6 else POS3
        st = tuple(float(x) for x in stacks) if stacks else (float(os.environ.get("ARENA_STACK", 100)),) * seats   # per-seat stacks (duel.py), else one stack for all
        self.s = NoLimitTexasHoldem.create_state(AUTO, False, 0, (0.5, 1), 1, st, seats, mode=Mode.CASH_GAME)
        self.actions = []          # dicts: street, seat, pos, kind, label, amount, pot_before, detail
        self.pre = []              # preflop line tokens for text
        self.post = []             # postflop line tokens (per street), with dealt-card markers
        self.aggressor = None      # seat of last preflop raiser
        self.raises = 0
        self.decisions = []        # model decision records
    def positions_in(self):
        return [i for i in range(self.n) if self.s.statuses[i]]
    def street_name(self):
        return ["preflop", "Flop", "Turn", "River"][self.s.street_index]
    def pot(self): return self.s.total_pot_amount   # PokerKit's total already includes uncollected bets
    # ---------- text rendering (matches src/make_poker.py conventions) ----------
    def preflop_text(self):
        prefix = ["UTG folds", "HJ folds", "CO folds"] if self.n == 3 else []   # a 3-handed hand is a 6-max hand after three folds
        line = prefix + self.pre
        return ", ".join(line) if line else "no action yet"
    def labels_for(self, hero):
        """IP/OOP labels for a heads-up post-flop pot, else position names (multiway: out of distribution)."""
        alive = self.positions_in()
        if len(alive) == 2:
            a, b = alive; first = a if POSTFLOP_ORDER.index(self.POS[a]) < POSTFLOP_ORDER.index(self.POS[b]) else b
            return {first: "OOP", (b if first == a else a): "IP"}
        return {i: self.POS[i] for i in range(self.n)}
    def hero_position_text(self, hero, labels):
        if self.s.street_index == 0: return POS[hero]
        lab = labels.get(hero, self.POS[hero]); return f"{lab} ({'in position' if lab == 'IP' else 'out of position'})" if lab in ("IP", "OOP") else lab
    def spot(self, hero):
        """PokerBench-style state + option menu for the seat to act."""
        s = self.s; hc = hi_first(" ".join(cardstr(c) for c in s.hole_cards[hero])); pot = self.pot()
        to_call = s.checking_or_calling_amount; stack = s.stacks[hero]
        opts = []
        if s.street_index == 0:
            pot_bb = pot
            state = {"street": "preflop", "hero_position": self.POS[hero], "hero_cards": hc, "action_so_far": self.preflop_text(),
                     "pot_bb": round(pot_bb, 1), "players_still_in": len(self.positions_in()), "raises_so_far": self.raises}
            opts = self.preflop_options(hero, to_call, stack)
        else:
            labels = self.labels_for(hero)
            board = [cardstr(c) for c in s.board_cards]; b = " | ".join(x for x in (" ".join(board[:3]), " ".join(board[3:4]), " ".join(board[4:5])) if x)
            agg = labels.get(self.aggressor, self.POS[self.aggressor] if self.aggressor is not None else "none") if self.aggressor is not None else "none"
            state = {"street": self.street_name(), "hero_position": self.hero_position_text(hero, labels), "hero_cards": hc, "board": b,
                     "preflop_action": self.preflop_text(), "preflop_aggressor": agg,
                     "postflop_action": ", ".join(self.post) if self.post else "no postflop action yet", "pot": round(pot, 1)}
            opts = self.postflop_options(hero, to_call, stack, pot)
        return state, opts
    def preflop_options(self, hero, to_call, stack):
        s = self.s; opts = []
        facing = s.bets[hero] < max(s.bets)
        if facing: opts.append("fold")
        opts.append("call" if facing else "check")
        mx = max(s.bets); pos = self.POS[hero]
        if self.raises == 0:
            size = {"UTG": 2.0, "HJ": 2.0, "CO": 2.0, "BTN": 2.3, "SB": 3.0, "BB": 3.0}[pos]
            if pos == "BB" and not facing:  # facing limpers: iso-raise sizes as in the data
                opts += ["3.0bb", "5.0bb"]
            else: opts.append(f"{size:.1f}bb")
        elif self.raises == 1:
            ip = POSTFLOP_ORDER.index(pos) > POSTFLOP_ORDER.index(self.POS[self.aggressor]) if self.aggressor is not None else True
            size = round((3.0 if ip else 4.0) * mx * 2) / 2
            opts.append(f"{size:.1f}bb" if size < stack * 0.6 else "allin")
        elif self.raises == 2:
            size = round(2.3 * mx * 2) / 2
            opts.append(f"{size:.1f}bb" if size < stack * 0.6 else "allin")
        else:
            opts.append("allin")
        if "allin" not in opts and self.raises >= 1 and stack <= 2.5 * mx: opts = [o for o in opts if not o.endswith("bb")] + ["allin"]
        return list(dict.fromkeys(opts))
    def postflop_options(self, hero, to_call, stack, pot):
        s = self.s; opts = []
        facing = to_call > 0
        if facing:
            opts += ["Fold", "Call"]
            raise_to = round(1.5 * pot)
            if raise_to < stack + s.bets[hero] and raise_to > max(s.bets): opts.append(f"Raise {raise_to}")
            elif stack > 0: opts.append("Raise all-in")
        else:
            opts.append("Check")
            sizes = [0.75, 1.25] if self.s.street_index == 2 else [0.75]
            for f in sizes:
                amt = max(1, round(f * pot))
                if amt < stack: opts.append(f"Bet {amt}")
            if stack <= 1.25 * pot and stack > 0: opts.append("Bet all-in")
        return opts
    # ---------- applying an option ----------
    def apply(self, hero, opt, detail=None):
        s = self.s; pot_before = self.pot(); street = self.street_name(); label = opt
        ol = opt.lower()
        if ol == "fold":
            if s.street_index == 0: self.folded_pre.add(hero)
            s.fold(); kind = "fold"; amt = 0
        elif ol in ("check", "call"): amt = s.checking_or_calling_amount; s.check_or_call(); kind = ol
        elif ol.endswith("bb"):  # preflop raise-to in bb
            amt = float(ol[:-2]); amt = min(max(amt, s.min_completion_betting_or_raising_to_amount), s.max_completion_betting_or_raising_to_amount); s.complete_bet_or_raise_to(amt); kind = "raise"
        elif ol == "allin" or ol.endswith("all-in"):
            amt = s.max_completion_betting_or_raising_to_amount
            if s.can_complete_bet_or_raise_to(amt): s.complete_bet_or_raise_to(amt); kind = "allin"
            else: amt = s.checking_or_calling_amount; s.check_or_call(); kind = "call"
        elif ol.startswith(("bet ", "raise ")):
            amt = float(ol.split()[1]); amt = min(max(amt, s.min_completion_betting_or_raising_to_amount), s.max_completion_betting_or_raising_to_amount)
            s.complete_bet_or_raise_to(amt); kind = "bet" if ol.startswith("bet") else "raise"
        else: raise ValueError(opt)
        # text lines
        pos = self.POS[hero]
        if street == "preflop":
            if kind == "fold": self.pre.append(f"{pos} folds")
            elif kind == "call": self.pre.append(f"{pos} calls")
            elif kind == "check": self.pre.append(f"{pos} checks")
            elif kind == "allin": self.pre.append(f"{pos} goes all-in"); self.aggressor = hero; self.raises += 1
            else: self.pre.append(f"{pos} raises to {fmt(amt)}bb"); self.aggressor = hero; self.raises += 1
        else:
            lab = self.labels_for(hero).get(hero, pos)
            self.post.append(f"{lab} {kind}" + (f" {fmt(amt)}" if kind in ("bet", "raise", "allin") else ""))
        self.actions.append({"street": street, "seat": hero, "pos": pos, "kind": kind, "label": label, "amount": amt, "pot_before": round(pot_before, 1), "detail": detail})
    def play(self):
        s = self.s; deck = list(self.deck)
        for i in range(2 * self.n): s.deal_hole(deck.pop(0))
        from engine import cardstr as _cs
        self.holes = [" ".join(_cs(c) for c in h) for h in s.hole_cards]
        self.folded_pre = set()
        while s.status:
            if s.can_deal_board():
                n = 3 if len(s.board_cards) == 0 else 1
                cards = "".join(deck.pop(0) for _ in range(n)); s.deal_board(cards)
                if len(s.board_cards) > 3: self.post.append(f"[{' '.join(cards[i:i+2] for i in range(0, len(cards), 2))} is dealt]")
                continue
            if s.actor_index is None:
                # nothing to act (all-in runout) -> let PokerKit proceed by dealing
                if s.can_deal_board(): continue
                break
            hero = s.actor_index; agent = self.agents[hero]
            state, opts = self.spot(hero); t0 = time.perf_counter()
            opt, detail = agent.act(state, opts, self)
            if opt not in opts: opt = opts[0] if len(opts) == 1 else ("check" if "check" in opts else ("Check" if "Check" in opts else ("call" if "call" in opts else ("Call" if "Call" in opts else opts[0]))))
            if detail is not None: detail = {**detail, "options": opts, "state": state, "latency_ms": round((time.perf_counter() - t0) * 1000)}
            self.apply(hero, opt, detail)
        return self.record()
    def record(self):
        s = self.s
        return {"hand_no": self.hand_no, "rotation": self.rotation, "seats": [{"seat": i, "pos": self.POS[i], "agent": a.name, "kind": a.kind, "cards": self.holes[i], "payoff": round(s.payoffs[i], 2), "folded": not s.statuses[i]} for i, a in enumerate(self.agents)],
                "board": " ".join(cardstr(c) for c in s.board_cards), "actions": self.actions, "final_pot": round(sum(abs(p) for p in s.payoffs if p < 0), 1),
                "showdown": len(self.positions_in()) > 1, "saw_flop": [i for i in range(self.n) if i not in self.folded_pre] if len(s.board_cards) else [], "multiway_postflop": len(s.board_cards) > 0 and (self.n - len(self.folded_pre)) > 2, "seats_n": self.n}
