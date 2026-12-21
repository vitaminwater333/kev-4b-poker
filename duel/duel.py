"""Duplicate 6-max match for one model (kev4b-full or kev4b-spin) against a fixed field.
Every deal is fully determined by (seed, deal): the deck, the per-seat stacks and the opponents' random draws, so running
the same seed with --model full and --model spin gives both models exactly the same cards, stacks and opponents.
Each deal is played 6 times with the model rotated through all six seats (duplicate dealing: it holds every seat's cards once).
usage (on the GPU host, models local): python duel.py --model full --stacks fixed --deals 2000 --shard 0 --shards 3 --dir out/6max/full
"""
import argparse, json, os, random, sys, time, math, statistics, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "arena"))
from engine import Hand, fresh_deck
import agents as A

def stack_profile(rng, kind):
    """Per-seat starting stacks in big blinds for one deal."""
    if kind == "fixed": return [100.0] * 6
    out = []
    for _ in range(6):                       # varied: short, medium, standard, deep and very deep, like a real table where people are up or down
        u = rng.random()
        if u < 0.20: s = rng.uniform(15, 40)
        elif u < 0.45: s = rng.uniform(40, 80)
        elif u < 0.70: s = rng.uniform(80, 130)
        elif u < 0.90: s = rng.uniform(130, 220)
        else: s = rng.uniform(220, 350)
        out.append(round(s, 1))
    return out

def bucket(s):
    return "15-40" if s < 40 else "40-80" if s < 80 else "80-130" if s < 130 else "130-220" if s < 220 else "220+"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["full", "spin", "merged", "merged3", "merged4"], required=True); ap.add_argument("--stacks", choices=["fixed", "varied"], default="fixed")
    ap.add_argument("--deals", type=int, default=2000); ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--opponents", default="reg80,reg75,rec68,tag,station"); ap.add_argument("--full-url", default="http://127.0.0.1:8011"); ap.add_argument("--spin-url", default="http://127.0.0.1:8009"); ap.add_argument("--merged-url", default="http://127.0.0.1:8012"); ap.add_argument("--merged3-url", default="http://127.0.0.1:8013")
    ap.add_argument("--dir", required=True); a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    if a.model in ("merged3", "merged4"): model = A.SeatsAwareAgent(name="kev4b-" + a.model, url=a.merged3_url)     # merged4 is served on the same port (:8013)
    elif a.model == "merged": model = A.StackAwareAgent(name="kev4b-merged", url=a.merged_url)
    else: model = A.ModelAgent(name="kev4b-" + a.model, url=a.full_url if a.model == "full" else a.spin_url)
    opps = []
    for i, k in enumerate(a.opponents.split(",")):
        ag = A.make(k)
        if isinstance(ag, A.ModelAgent): ag.url = a.full_url             # the human-like regulars sample from kev4b-full in both matches
        ag.name = f"{ag.name}-{i + 1}"; opps.append(ag)
    field = [model] + opps; assert len(field) == 6
    hp = os.path.join(a.dir, "hands.jsonl"); sp = os.path.join(a.dir, "state.json"); cp = os.path.join(a.dir, "carried.json")
    carried = {}                                                           # results played on an earlier GPU host (only their per-deal nets survive)
    if os.path.exists(cp):
        try:
            carried = json.load(open(cp)); carried["deal_nets"] = {int(k): float(v) for k, v in carried.get("deal_nets", {}).items()}
        except Exception as e: print("carried.json not usable:", e, flush=True); carried = {}
    done = {}                                                              # resume: deals already complete in this shard
    if os.path.exists(hp):
        per = collections.defaultdict(list)
        for l in open(hp):
            try: r = json.loads(l); per[r["deal"]].append(r)
            except Exception: pass
        done = {d: rs for d, rs in per.items() if len(rs) == 6 and d not in carried.get("deal_nets", {})}   # a carried deal replayed here is dropped: counted once
        with open(hp, "w") as f:
            for d in sorted(done):
                for r in done[d]: f.write(json.dumps(r) + "\n")
    st = {"model": a.model, "stacks": a.stacks, "seed": a.seed, "shard": a.shard, "shards": a.shards, "opponents": a.opponents, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    deal_net = {d: sum(r["net"] for r in rs) for d, rs in done.items()}
    agg = collections.defaultdict(float); cnt = collections.Counter()
    for rs in done.values():
        for r in rs: agg[r["bucket"]] += r["net"]; cnt[r["bucket"]] += 1
    if carried.get("deal_nets"):
        for d, v in carried["deal_nets"].items(): deal_net[d] = v; done[d] = []
        for k, v in carried.get("by_bucket", {}).items(): agg[k] += v["net"]; cnt[k] += v["hands"]
        st["started"] = carried.get("started", st["started"]); print(f"carried from the earlier host: {len(carried['deal_nets'])} deals; played here: {len(done) - len(carried['deal_nets'])}", flush=True)
    elif not done and os.path.exists(sp):
        # moved to a new GPU host with only state.json (the hands log stayed on the old machine): its per-deal nets and stack
        # buckets are enough to continue; every deal is fixed by (seed, deal), so the rest play exactly as they would have
        try:
            old = json.load(open(sp))
            if (old.get("seed"), old.get("stacks"), old.get("opponents"), old.get("model")) == (a.seed, a.stacks, a.opponents, a.model):
                deal_net = {int(k): float(v) for k, v in old.get("deal_nets", {}).items()}; done = {d: [] for d in deal_net}
                for k, v in old.get("by_bucket", {}).items(): agg[k] += v["net"]; cnt[k] += v["hands"]
                st["started"] = old.get("started", st["started"]); print(f"resumed from state.json: {len(deal_net)} deals", flush=True)
        except Exception as e: print("state.json not usable:", e, flush=True)
    errs = 0; t0 = time.time(); fh = open(hp, "a"); resumed = len(deal_net)
    def dump(running=True):
        n = 6 * len(deal_net)
        nets = [deal_net[d] for d in sorted(deal_net)]
        out = dict(st); out.update({"deals_done": len(deal_net), "hands": n, "net_bb": round(sum(nets), 2),
            "deal_nets": {str(d): round(deal_net[d], 3) for d in sorted(deal_net)}, "by_bucket": {k: {"net": round(agg[k], 2), "hands": cnt[k]} for k in cnt},
            "errors": errs + model.errors, "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "running": running,
            "target_deals": len([d for d in range(a.deals) if d % a.shards == a.shard]), "rate_hands_per_min": round(6 * (len(deal_net) - resumed) / max((time.time() - t0) / 60, 1e-6), 1)})
        json.dump(out, open(sp + ".tmp", "w")); os.replace(sp + ".tmp", sp)
    dump(); hand_no = 0; last = time.time()                                  # show carried + resumed deals on the dashboard straight away
    for d in range(a.deals):
        if d % a.shards != a.shard or d in done: continue
        drng = random.Random(a.seed * 1000003 + d); deck = fresh_deck(drng); stacks = stack_profile(drng, a.stacks)
        tot = 0.0; recs = []
        for r in range(6):
            random.seed(a.seed * 7919 + d * 6 + r)                         # the regulars' sampling repeats exactly for both models
            seating = [field[(i - r) % 6] for i in range(6)]                # the model sits at seat r, with that seat's cards and stack
            hand_no += 1; h = Hand(seating, deck, hand_no, r, seats=6, stacks=stacks)
            try: rec = h.play()
            except Exception as e:
                errs += 1; print("hand error:", e, flush=True); continue
            net = rec["seats"][r]["payoff"]; tot += net
            recs.append({"deal": d, "rot": r, "seat_stack": stacks[r], "eff": round(min(stacks[r], max(s for i, s in enumerate(stacks) if i != r)), 1), "bucket": bucket(stacks[r]), "net": net, "pos": rec["seats"][r]["pos"], "cards": rec["seats"][r]["cards"]})
        if len(recs) != 6: continue
        for x in recs: fh.write(json.dumps(x) + "\n"); agg[x["bucket"]] += x["net"]; cnt[x["bucket"]] += 1
        fh.flush(); deal_net[d] = tot; done[d] = recs
        if time.time() - last > 15: dump(); last = time.time()
    dump(running=False); print("SHARD_DONE", a.model, a.stacks, a.shard, flush=True)

if __name__ == "__main__":
    main()
