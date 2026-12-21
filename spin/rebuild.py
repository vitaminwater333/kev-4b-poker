"""Keep only complete tournaments played before the first model error in each shard; rebuild state.json from them."""
import json, glob, os, shutil, sys
LEVEL_START = 500
for d in ("runA", "runB"):
    for sd in sorted(glob.glob(f"{d}/s*")):
        hp = os.path.join(sd, "hands.jsonl"); sp = os.path.join(sd, "state.json")
        if not os.path.exists(hp): continue
        hs = [json.loads(l) for l in open(hp)]; st = json.load(open(sp))
        by = {}
        for h in hs: by.setdefault(h["tournament"], []).append(h)
        keep = []
        for t, th in sorted(by.items()):
            bad = any((a.get("detail") or {}).get("error") for h in th for a in h["actions"])
            done = sum(1 for v in th[-1]["chips_after"].values() if v > 0) == 1
            if bad or not done: break
            keep.append((t, th))
        names = list(st["wins"]); me = names[0]
        new = dict(st); new.update({"hands": 0, "tournaments": 0, "wins": {n: 0 for n in names}, "places": {n: [0, 0, 0] for n in names}, "model_chip_bb": 0.0, "model_decisions": 0, "errors": 0, "curve": [], "recent": [], "done": True, "live": None})
        out = []
        for t, th in keep:
            bust = []
            for h in th:
                out.append(h); new["hands"] += 1
                mi = next((i for i, s in enumerate(h["seats"]) if s["agent"] == me), None)
                if mi is not None: new["model_chip_bb"] += h["seats"][mi]["payoff"]; new["model_decisions"] += sum(1 for x in h["actions"] if x["seat"] == mi)
                new["curve"].append(round(new["model_chip_bb"], 2))
                for n, v in h["chips_after"].items():
                    if v <= 0 and n not in bust: bust.append(n)
            win = next(n for n, v in th[-1]["chips_after"].items() if v > 0); new["tournaments"] += 1; new["wins"][win] += 1
            for place, n in enumerate(([win] + list(reversed(bust)))[:3]): new["places"][n][place] += 1
            new["recent"] = ([{"t": new["tournaments"], "winner": win, "hands": len(th), "final_level": th[-1]["level"]}] + new["recent"])[:30]
        new["target_hands"] = new["hands"]
        shutil.copy(hp, hp + ".before_outage"); open(hp, "w").write("".join(json.dumps(h) + "\n" for h in out)); json.dump(new, open(sp, "w"))
        print(sd, "kept", new["tournaments"], "tournaments,", new["hands"], "clean hands of", len(hs))
