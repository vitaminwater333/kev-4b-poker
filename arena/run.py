"""Match runner with duplicate dealing: every deal is played 6 times with the seating rotated, so the model sees each
seat's cards once. Writes arena/state.json (metrics) and arena/hands.jsonl (recent hands) for the live dashboard.
usage: .venv/bin/python run.py --deals 200 --opponents tag,tag,station,station,random --name match1"""
import argparse, json, random, time, statistics, os, math, collections
from engine import Hand, fresh_deck, POS
from agents import make
HERE = os.path.dirname(os.path.abspath(__file__))
def ci95(xs):
    if len(xs) < 2: return None
    return 1.96 * statistics.stdev(xs) / math.sqrt(len(xs))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--deals", type=int, default=100); ap.add_argument("--opponents", default="tag,tag,station,station,random")
    ap.add_argument("--name", default="match"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--rotations", type=int, default=6); ap.add_argument("--resume", action="store_true", help="continue the match recorded in hands.jsonl/state.json"); ap.add_argument("--seats", type=int, default=6, choices=[3, 6]); ap.add_argument("--stack", type=float, default=100, help="starting stack in big blinds (every hand)"); ap.add_argument("--dir", default=HERE, help="where state.json / hands.jsonl are written"); a = ap.parse_args()
    os.environ["ARENA_STACK"] = str(a.stack)
    HERE_D = a.dir; a.rotations = a.seats if a.rotations == 6 else a.rotations
    rng = random.Random(a.seed); kinds = ["model"] + a.opponents.split(",")
    assert len(kinds) == a.seats, f"need model + {a.seats - 1} opponents"
    agents = [make(k) for k in kinds]
    for i, ag in enumerate(agents):
        if ag.kind != "model": ag.name = f"{ag.name}-{i}"
    model = agents[0]
    stats = {"name": a.name, "opponents": a.opponents, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "deals_target": a.deals, "deals": 0, "hands": 0,
             "model_net": 0.0, "per_deal": [], "curve": [], "by_kind": collections.defaultdict(lambda: {"net": 0.0, "hands": 0}),
             "vpip": 0, "pfr": 0, "preflop_hands": 0, "showdowns": 0, "showdowns_won": 0, "wins": 0, "decisions": 0, "latency": [], "multiway": 0,
             "biggest_win": 0.0, "biggest_loss": 0.0, "agree_top": 0, "streak": 0, "best_streak": 0, "errors": 0}
    hands_path = os.path.join(HERE_D, "hands.jsonl"); target_path = os.path.join(HERE_D, "target.json")
    def dump():
        st = dict(stats); st["by_kind"] = dict(stats["by_kind"]); n = stats["hands"] or 1
        lat = sorted(stats["latency"])[-500:] if stats["latency"] else []
        st["bb100"] = stats["model_net"] / n * 100; st["bb100_ci95"] = (ci95([d * 100 for d in stats["per_deal"]]) if len(stats["per_deal"]) > 1 else None)
        st["vpip_pct"] = stats["vpip"] / max(stats["preflop_hands"], 1) * 100; st["pfr_pct"] = stats["pfr"] / max(stats["preflop_hands"], 1) * 100
        st["wsd_pct"] = stats["showdowns_won"] / max(stats["showdowns"], 1) * 100; st["win_pct"] = stats["wins"] / n * 100
        st["latency_median_ms"] = lat[len(lat) // 2] if lat else None; st["latency"] = None; st["per_deal"] = None
        st["opp_bb100"] = {k: v["net"] / max(v["hands"], 1) * 100 for k, v in stats["by_kind"].items()}
        st["deals_target"] = a.deals; st["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()); st["running"] = stats["deals"] < a.deals
        st["seats"] = a.seats; json.dump(st, open(os.path.join(HERE_D, "state.json"), "w"))
    def ingest(rec, mseat):
        me = rec["seats"][mseat]; net = me["payoff"]
        stats["hands"] += 1; stats["model_net"] += net; stats["wins"] += net > 0
        stats["biggest_win"] = max(stats["biggest_win"], net); stats["biggest_loss"] = min(stats["biggest_loss"], net)
        stats["streak"] = stats["streak"] + 1 if net > 0 else 0; stats["best_streak"] = max(stats["best_streak"], stats["streak"])
        for sd in rec["seats"]:
            if sd["kind"] != "model": stats["by_kind"][sd["kind"]]["net"] += sd["payoff"]; stats["by_kind"][sd["kind"]]["hands"] += 1
        pre = [x for x in rec["actions"] if x["seat"] == mseat and x["street"] == "preflop"]
        stats["preflop_hands"] += 1
        if any(x["kind"] in ("call", "raise", "allin") and not (x["kind"] == "call" and x["amount"] == 0) for x in pre): stats["vpip"] += 1
        if any(x["kind"] in ("raise", "allin") for x in pre): stats["pfr"] += 1
        if rec["showdown"] and not me["folded"]: stats["showdowns"] += 1; stats["showdowns_won"] += net > 0
        if rec["multiway_postflop"]: stats["multiway"] += 1
        for x in rec["actions"]:
            if x["seat"] == mseat and x["detail"]:
                stats["decisions"] += 1; stats["latency"].append(x["detail"].get("latency_ms", 0))
                if x["detail"].get("error"): stats["errors"] += 1
        stats["curve"].append(round(stats["model_net"], 2)); return net
    hand_no = 0; t0 = time.time(); start_deal = 0
    if a.resume and os.path.exists(hands_path):
        try: old = json.load(open(os.path.join(HERE_D, "state.json"))); stats["name"] = old.get("name", a.name); stats["started"] = old.get("started", stats["started"])
        except Exception: pass
        deal_nets = collections.defaultdict(float); last_deal = -1
        for l in open(hands_path):
            if not l.strip(): continue
            rec = json.loads(l); deal_nets[rec["deal"]] += ingest(rec, rec["model_seat"]); hand_no = rec["hand_no"]; last_deal = rec["deal"]
        for d in sorted(deal_nets): stats["per_deal"].append(deal_nets[d] / a.rotations)
        stats["deals"] = last_deal + 1; start_deal = last_deal + 1
        for _ in range(start_deal): fresh_deck(rng)          # advance the seeded deck sequence past the deals already played
        print(f"resumed: {stats['hands']} hands, {stats['deals']} deals, net {stats['model_net']:+.1f}", flush=True)
    else:
        open(hands_path, "w").close()
    d = start_deal
    while d < a.deals:
        if os.path.exists(target_path):
            try:
                t = int(json.load(open(target_path)).get("deals", a.deals))
                if t != a.deals: a.deals = t; print(f"target changed to {a.deals} deals", flush=True)
            except Exception: pass
        deck = fresh_deck(rng); deal_net = 0.0
        for r in range(a.rotations):
            seating = [agents[(i - r) % a.seats] for i in range(a.seats)]   # model sits at seat r
            hand_no += 1; h = Hand(seating, deck, hand_no, r, seats=a.seats); rec = h.play(); rec["deal"] = d; rec["model_seat"] = r
            net = ingest(rec, r); deal_net += net; rec["model_net"] = net; rec["elapsed_s"] = round(time.time() - t0)
            with open(hands_path, "a") as f: f.write(json.dumps(rec) + "\n")
            if stats["hands"] % 3 == 0: dump()
        stats["deals"] += 1; stats["per_deal"].append(deal_net / a.rotations); dump()
        print(f"deal {d+1}/{a.deals} hands {stats['hands']} net {stats['model_net']:+.1f} bb  bb/100 {stats['model_net']/stats['hands']*100:+.1f}  {time.time()-t0:.0f}s", flush=True)
        d += 1
    dump(); print("MATCH_DONE", flush=True)
if __name__ == "__main__": main()
