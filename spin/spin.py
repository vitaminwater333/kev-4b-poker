"""Spin & Go simulator: 3 players, 25 bb starting stacks, blinds rising every few hands, winner takes all.
The model plays one seat against two regular-strength opponents (the model sampled with temperature: ~80% and ~75% GTO).
--adjust: the model's seat gets option menus re-sized for short stacks (small opens, jam-or-fold when short, commit rules)."""
import argparse, json, os, random, sys, time, http.client, math, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "arena"))
import engine as E
from engine import Hand, fresh_deck, cardstr
from agents import NoisyModelAgent, ModelAgent
sys.path.insert(0, os.path.join(HERE, "..", "charts")); import advice as CHARTS; import spinprompt as SPIN

LEVELS = [(10, 20), (15, 30), (20, 40), (30, 60), (40, 80), (50, 100), (60, 120), (80, 160), (100, 200), (120, 240), (150, 300), (200, 400), (250, 500), (300, 600), (400, 800)]
START = 500; HANDS_PER_LEVEL = 8

class KeepAliveMixin:
    """One persistent HTTP connection to the model per agent (saves the connection set-up round trip on every decision)."""
    def act(self, state, opts, hand):
        body = json.dumps({"state": state, "model": "kev-latest", "questions": {"action": {"type": "choice", "instructions": getattr(self, "_ins", None) or self.INS, "criteria": {o: None for o in opts}}}}).encode()
        for attempt in range(240):                      # wait out a model outage (up to ~1 h) instead of playing a fallback move
            try:
                if getattr(self, "_c", None) is None: self._c = http.client.HTTPConnection("127.0.0.1", getattr(self, "port", 8009), timeout=60)
                self._c.request("POST", "/v1/systemone", body=body, headers={"content-type": "application/json"}); r = self._c.getresponse(); data = r.read()
                if r.status != 200: raise RuntimeError(f"HTTP {r.status}")
                a = json.loads(data)["answers"]["action"]; return a["choice"], {"probabilities": a["probabilities"]}
            except Exception as e:
                try: self._c.close()
                except Exception: pass
                self._c = None; time.sleep(min(15, 2 + 3 * attempt))
        self.errors += 1; fb = next((o for o in opts if o.lower() in ("check", "call")), opts[0]); return fb, {"probabilities": {}, "error": "model unreachable"}
class Model(KeepAliveMixin, ModelAgent): pass
class Noisy(KeepAliveMixin, NoisyModelAgent):
    def act(self, state, opts, hand):
        choice, detail = KeepAliveMixin.act(self, state, opts, hand); p = (detail or {}).get("probabilities") or {}
        if not p: return choice, None
        ks = list(p); z = [math.log(max(p[k], 1e-6)) / self.T for k in ks]; m = max(z); w = [math.exp(x - m) for x in z]; r = random.random() * sum(w)
        for k, x in zip(ks, w):
            r -= x
            if r <= 0: return k, None
        return ks[-1], None

class Chart(Model):
    """Pre-flop from the short-stack charts (mixed strategies sampled); after the flop, and where the charts do not reach, Kev-4B."""
    menu = "guide"
    def act(self, state, opts, hand):
        if hand.s.street_index == 0:
            me = hand.agents.index(self)
            folded = {a["seat"] for a in hand.actions if a["street"] == "preflop" and a["kind"] == "fold"}
            pre = [(a["pos"], a["kind"], a["amount"] if a["kind"] in ("raise", "allin") else None) for a in hand.actions if a["street"] == "preflop"]
            adv = CHARTS.advise(hand.n, hand.POS[me], hand.POS, hand.start_stacks, folded, pre, hand.holes[me] if hasattr(hand, "holes") else "")
            if adv and adv.get("covered"):
                ks = list(adv["probabilities"]); r = random.random() * sum(adv["probabilities"].values()); pick = ks[-1]
                for k in ks:
                    r -= adv["probabilities"][k]
                    if r <= 0: pick = k; break
                o = self.to_option(pick, opts)
                if o is not None:
                    self.chart_moves = getattr(self, "chart_moves", 0) + 1
                    return o, {"probabilities": adv["probabilities"], "chart": adv["chart"]}
        self.model_moves = getattr(self, "model_moves", 0) + 1
        return Model.act(self, state, opts, hand)
    @staticmethod
    def to_option(play, opts):
        low = {o.lower(): o for o in opts}
        if play == "fold": return low.get("fold") or low.get("check")
        if play == "call": return low.get("call") or low.get("check")
        if play == "check": return low.get("check")
        if play == "shove": return low.get("allin") or next((o for o in reversed(opts) if o.endswith("bb")), None)
        if play == "raise":
            sized = [o for o in opts if o.endswith("bb")]
            return min(sized, key=lambda o: float(o[:-2])) if sized else low.get("allin")
        return None

def spin_menu(hand, hero):
    """kev4b-spin's trained pre-flop menu for this spot, or None (then the standard menu and prompt are used)."""
    s = hand.s; others = [j for j in range(hand.n) if j != hero and s.statuses[j]]
    S0 = SPIN.effective(hero, hand.start_stacks, others)
    if not SPIN.applies(hand.n, S0): return None, S0
    facing = s.bets[hero] < max(s.bets); shove = any(s.stacks[j] == 0 for j in others)
    if not facing: return None, S0                         # nothing to call (e.g. an all-in for less than the big blind): standard menu
    return SPIN.options(shove, hand.raises > 0, facing, S0), S0

class SpinKev(Model):
    """kev4b-spin (served on :8010): its Spin & Go prompt and menu pre-flop, the standard prompt and menus after the flop."""
    menu = "spin"; port = 8010
    def act(self, state, opts, hand):
        if hand.s.street_index == 0:
            m, S0 = spin_menu(hand, hand.agents.index(self))
            if m and list(opts) == m:
                self._ins = SPIN.instruction(hand.n, S0); state = dict(state); state["effective_stack_bb"] = S0
                try: return KeepAliveMixin.act(self, state, opts, hand)
                finally: self._ins = None
        return KeepAliveMixin.act(self, state, opts, hand)

class SpinHand(Hand):
    """A hand with per-seat stacks (in big blinds). 3-handed: index 0 SB, 1 BB, 2 BTN. Heads-up: index 0 BB, 1 SB/BTN (PokerKit's order)."""
    def __init__(self, agents, deck, hand_no, stacks, adjust_seats=(), mode="sizing25"):
        n = len(agents); self.agents, self.deck, self.hand_no, self.rotation, self.n = agents, deck, hand_no, 0, n
        self.POS = ["SB", "BB", "BTN"] if n == 3 else ["BB", "SB"]
        # tournament mode: cash-game mode crashes PokerKit when a player all-in for less than a blind is called and the third folds
        self.s = E.NoLimitTexasHoldem.create_state(E.AUTO, False, 0, (0.5, 1), 1, tuple(float(x) for x in stacks), n, mode=E.Mode.TOURNAMENT)
        self.actions = []; self.pre = []; self.post = []; self.aggressor = None; self.raises = 0; self.decisions = []; self.adjust = set(adjust_seats); self.mode = mode
        self.start_stacks = [float(x) for x in stacks]
        self.adjust |= {i for i, ag in enumerate(agents) if getattr(ag, "menu", None) in ("guide", "spin")}   # chart players use the short-stack menu
    def apply(self, hero, opt, detail=None):
        if opt.lower() == "fold" and not self.s.can_fold():
            opt = "check" if self.s.street_index == 0 else "Check"      # tournament mode forbids folding when nothing is owed
        ol = opt.lower()
        if (ol.endswith("bb") or ol.startswith(("bet ", "raise "))) and not self.s.can_complete_bet_or_raise_to():
            opt = "call" if self.s.checking_or_calling_amount > 0 else "check"        # raising closed (someone is all-in): it is a call
            if self.s.street_index: opt = opt.capitalize()
        return super().apply(hero, opt, detail)
    def preflop_text(self):
        prefix = ["UTG folds", "HJ folds", "CO folds"] + (["BTN folds"] if self.n == 2 else [])
        line = prefix + self.pre; return ", ".join(line) if line else "no action yet"
    def labels_for(self, hero):
        alive = self.positions_in()
        if len(alive) == 2:
            a, b = alive; order = ["BB", "SB"] if self.n == 2 else E.POSTFLOP_ORDER     # heads-up: the big blind acts first after the flop
            first = a if order.index(self.POS[a]) < order.index(self.POS[b]) else b
            return {first: "OOP", (b if first == a else a): "IP"}
        return {i: self.POS[i] for i in range(self.n)}
    def preflop_options(self, hero, to_call, stack):
        if hero not in self.adjust: return super().preflop_options(hero, to_call, stack)
        if getattr(self.agents[hero], "menu", None) == "spin":
            m, _ = spin_menu(self, hero); return m if m else super().preflop_options(hero, to_call, stack)
        if self.mode == "guide" or getattr(self.agents[hero], "menu", None) == "guide": return self.guide_preflop(hero, stack)
        s = self.s; facing = s.bets[hero] < max(s.bets); mx = max(s.bets); pos = self.POS[hero]; eff = stack + s.bets[hero]
        opts = (["fold"] if facing else []) + (["call"] if facing else ["check"])
        if eff <= 12:                                   # push or fold
            return opts + ["allin"]
        if self.raises == 0:
            size = 2.5 if pos == "SB" else (3.0 if pos == "BB" else 2.0)
            opts.append(f"{size:.1f}bb")
            if eff <= 18: opts.append("allin")
        elif self.raises == 1:
            ip = pos in ("BTN",) or (self.n == 2 and pos == "SB")
            size = round((2.75 if ip else 3.25) * mx * 2) / 2
            opts.append("allin" if size >= 0.4 * eff else f"{size:.1f}bb")
        else: opts.append("allin")
        return list(dict.fromkeys(opts))
    def guide_preflop(self, hero, stack):
        """Short-stack 3-handed pre-flop menu from the 25bb guide: min-raise opens, all-in always available, re-jam instead of small 3-bets."""
        s = self.s; facing = s.bets[hero] < max(s.bets); pos = self.POS[hero]; eff = stack + s.bets[hero]
        opts = (["fold", "call"] if facing else ["check"])
        if eff <= 12: return opts + ["allin"]                                  # push / fold
        if self.raises == 0:
            opts.append("3.0bb" if pos == "BB" else "2.0bb")                   # min-raise (iso-raise from the BB over a limp)
            opts.append("allin")
        elif self.raises == 1 and eff > 30:
            opts += [f"{round(3 * max(s.bets) * 2) / 2:.1f}bb", "allin"]
        else: opts.append("allin")                                             # facing a raise at <= 30bb: re-jam or not at all
        return list(dict.fromkeys(opts))
    def guide_postflop(self, hero, to_call, stack, pot):
        """Low-SPR menu: small c-bet, a bigger bet, all-in; commit rule; check-raise = all-in."""
        s = self.s; opts = []; spr = stack / max(pot, 1e-9)
        if to_call > 0:
            opts += ["Fold", "Call"]
            if stack > to_call: opts.append("Raise all-in")
            return opts
        opts.append("Check")
        if spr <= 1.5: return opts + ["Bet all-in"]
        for f in (0.33, 0.75):
            amt = max(1, round(f * pot, 1))
            opts.append("Bet all-in" if stack - amt < pot + 2 * amt else f"Bet {amt:g}")   # a bet leaving less than about a pot behind is all-in
        if spr <= 3: opts.append("Bet all-in")
        return list(dict.fromkeys(opts))
    def postflop_options(self, hero, to_call, stack, pot):
        if getattr(self.agents[hero], "menu", None) == "spin": return super().postflop_options(hero, to_call, stack, pot)
        if hero in self.adjust and (self.mode == "guide" or getattr(self.agents[hero], "menu", None) == "guide"): return self.guide_postflop(hero, to_call, stack, pot)
        opts = super().postflop_options(hero, to_call, stack, pot)
        if hero not in self.adjust: return opts
        out = []
        for o in opts:                                  # commit rule: a bet or raise leaving less than about half a pot behind becomes all-in
            if o.startswith("Bet ") and o != "Bet all-in":
                amt = float(o.split()[1]); o = "Bet all-in" if stack - amt < 0.5 * (pot + 2 * amt) else o
            elif o.startswith("Raise ") and o != "Raise all-in":
                amt = float(o.split()[1]); o = "Raise all-in" if amt >= 0.45 * (stack + self.s.bets[hero]) else o
            out.append(o)
        return list(dict.fromkeys(out))

class GuideModel(Model):
    menu = "guide"          # Kev-4B with the short-stack (25bb guide) menu

def play_tournament(players, order, button, deck_for, st, a, hp, dump, tno, extra):
    """One Spin & Go. order: player names clockwise; button: starting button index; deck_for(t): deck for hand t."""
    chips = {nm: START for nm in order}; t_hands = 0; bust = []; mi_name = players[0].name
    while sum(1 for v in chips.values() if v > 0) > 1:
        lvl = LEVELS[min(t_hands // HANDS_PER_LEVEL, len(LEVELS) - 1)]; sbc, bbc = lvl
        alive = [nm for nm in order if chips[nm] > 0]
        while order[button % 3] not in alive: button += 1
        bi = alive.index(order[button % 3])
        seat_names = [alive[(bi + 1) % 3], alive[(bi + 2) % 3], alive[bi]] if len(alive) == 3 else [alive[(bi + 1) % 2], alive[bi]]
        agents = [next(p for p in players if p.name == nm) for nm in seat_names]
        stacks = [chips[nm] / bbc for nm in seat_names]
        adjust = [i for i, nm in enumerate(seat_names) if a.adjust and nm == mi_name]
        h = SpinHand(agents, deck_for(t_hands), st["hands"] + 1, stacks, adjust, mode=a.mode)
        st["live"] = {"tournament": tno, "level": list(lvl), "chips": dict(chips), "seats": seat_names, **extra}
        rec = h.play()
        pay = [round(s["payoff"] * bbc) for s in rec["seats"]]; drift = sum(pay)
        if drift: pay[max(range(len(pay)), key=lambda i: pay[i])] -= drift
        for nm, p in zip(seat_names, pay): chips[nm] += p
        for i, nm in enumerate(seat_names):
            st.setdefault("chip_bb", {}).setdefault(nm, 0.0); st["chip_bb"][nm] += rec["seats"][i]["payoff"]
            st.setdefault("hands_by", {}).setdefault(nm, 0); st["hands_by"][nm] += 1
        if mi_name in seat_names:
            mi = seat_names.index(mi_name); st["model_chip_bb"] += rec["seats"][mi]["payoff"]; st["model_decisions"] += sum(1 for x in rec["actions"] if x["seat"] == mi)
        for nm in seat_names:
            if chips[nm] <= 0 and nm not in bust: bust.append(nm)
        rec.update({"tournament": tno, "level": list(lvl), "chips_after": dict(chips), "adjusted_seat": adjust, **extra}); hp.write(json.dumps(rec) + "\n"); hp.flush()
        st["hands"] += 1; t_hands += 1; button += 1
        st["curve"].append(round(st["model_chip_bb"], 2)); st["curve"] = st["curve"][-3000:]
        st["errors"] = sum(p.errors for p in players)
        if st["hands"] % 5 == 0: dump()
    winner = next(nm for nm, v in chips.items() if v > 0); finish = [winner] + list(reversed(bust))
    st["wins"][winner] += 1
    for place, nm in enumerate(finish[:3]): st["places"][nm][place] += 1
    st["recent"] = ([{"t": tno, "winner": winner, "hands": t_hands, "final_level": list(lvl), **extra}] + st["recent"])[:30]
    return finish, t_hands

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--hands", type=int, default=5000); ap.add_argument("--adjust", action="store_true"); ap.add_argument("--mode", default="sizing25", choices=["sizing25", "guide"]); ap.add_argument("--table", default="", help="custom line-up, hero first: guide,model,reg75 (guide = Kev-4B with the 25bb guide menu)"); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--dir", required=True)
    ap.add_argument("--resume", action="store_true", help="duplicate runs: continue a shard after its last complete deal set"); ap.add_argument("--model-port", type=int, default=8009, help="port of the kev4b-full server used by the Kev-4B / Reg seats"); ap.add_argument("--duplicate", action="store_true", help="replay every tournament's cards 6 times, once per seating order of the 3 players"); a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True); rng = random.Random(a.seed); random.seed(a.seed + 1)
    Model.port = a.model_port; Noisy.port = a.model_port
    if a.table:
        mk = {"chart": lambda: Chart(name="Chart player"), "guide": lambda: Model(name="Kev-4B (test C)"), "guide25": lambda: GuideModel(name="Kev-4B (25bb guide)"), "model": lambda: Model(name="Kev-4B"), "spin": lambda: SpinKev(name="kev4b-spin"), "reg80": lambda: Noisy("reg80", 1.5, "Reg80"), "reg75": lambda: Noisy("reg75", 2.0, "Reg75")}
        players = [mk[k]() for k in a.table.split(",")]
        if a.table.split(",")[0] == "guide": a.adjust = True; a.mode = "guide"
    else:
        players = [Model(name="Kev-4B" + ((" (25bb guide)" if a.mode == "guide" else " (25bb sizing)") if a.adjust else "")), Noisy("reg80", 1.5, "Reg80"), Noisy("reg75", 2.0, "Reg75")]
    names = [p.name for p in players]
    st = {"name": ("spin-duplicate" if a.duplicate else ("spin-25bb-guide" if a.mode == "guide" else "spin-25bb-sizing") if a.adjust else "spin-100bb-sizing"), "adjust": a.adjust, "mode": a.mode if a.adjust else "as_trained", "duplicate": a.duplicate, "players": names,
          "target_hands": a.hands, "hands": 0, "tournaments": 0, "wins": {n: 0 for n in names}, "places": {n: [0, 0, 0] for n in names}, "model_chip_bb": 0.0, "model_decisions": 0, "errors": 0,
          "curve": [], "recent": [], "sets": [], "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "done": False, "live": None}
    sp = os.path.join(a.dir, "state.json"); hpath = os.path.join(a.dir, "hands.jsonl"); set_no = 0
    if a.resume and a.duplicate and os.path.exists(sp):
        old = json.load(open(sp)); sets = old.get("sets", []); set_no = len(sets)
        keep = [l for l in open(hpath) if json.loads(l).get("set", 10 ** 9) <= set_no] if os.path.exists(hpath) else []
        open(hpath, "w").writelines(keep)                                   # drop the half-played set
        st["sets"] = sets; st["started"] = old.get("started", st["started"]); st["hands"] = len(keep); st["tournaments"] = 6 * set_no
        for n in names:
            st["wins"][n] = sum(x[n]["wins"] for x in sets); st["places"][n] = [sum(x[n]["places"][i] for x in sets) for i in range(3)]
        st["chip_bb"] = {n: sum(x[n]["bb"] for x in sets) for n in names}; st["hands_by"] = {n: sum(x[n]["hands"] for x in sets) for n in names}
        st["resumed"] = old.get("resumed", 0) + 1
        print(f"resumed after set {set_no}, {len(keep)} hands kept", flush=True)
    hp = open(hpath, "a")
    def dump():
        tmp = sp + ".tmp"; json.dump(st, open(tmp, "w")); os.replace(tmp, sp)
    import itertools
    while st["hands"] < a.hands:
        if a.duplicate:
            set_no += 1; set_seed = a.seed * 100000 + set_no; srng = random.Random(set_seed); button0 = srng.randrange(3)
            decks = {}
            def deck_for(t, set_seed=set_seed, decks=decks):
                if t not in decks: decks[t] = fresh_deck(random.Random(set_seed * 1000 + t))
                return decks[t]
            res = {n: {"wins": 0, "places": [0, 0, 0], "hands": 0, "bb": 0.0} for n in names}
            before = {n: (st.get("chip_bb", {}).get(n, 0.0), st.get("hands_by", {}).get(n, 0)) for n in names}
            for k, perm in enumerate(itertools.permutations(range(3))):
                order = [names[i] for i in perm]; random.seed(set_seed * 10 + k)
                st["tournaments"] += 1
                finish, th = play_tournament(players, order, button0, deck_for, st, a, hp, dump, st["tournaments"], {"set": set_no, "replay": k + 1})
                res[finish[0]]["wins"] += 1
                for pl, nm in enumerate(finish[:3]): res[nm]["places"][pl] += 1
                dump()
            for n in names:
                res[n]["bb"] = round(st["chip_bb"].get(n, 0.0) - before[n][0], 2); res[n]["hands"] = st["hands_by"].get(n, 0) - before[n][1]
            st["sets"].append(res); dump()
        else:
            st["tournaments"] += 1; deckrng = rng
            play_tournament(players, list(names), rng.randrange(3), lambda t: fresh_deck(deckrng), st, a, hp, dump, st["tournaments"], {}); dump()
    st["done"] = True; st["live"] = None; dump()
if __name__ == "__main__": main()
