"""Builds progress JSON for the chart jobs from their logs."""
import os, re, json, time
D = "./charts"
def rd(n):
    p = os.path.join(D, n)
    return (open(p).read(), os.path.getmtime(p)) if os.path.exists(p) else ("", 0)
def stages():
    out = []
    t, m = rd("equity2.log"); rows = [int(x) for x in re.findall(r"row (\d+)/169", t)]
    out.append({"name": "Heads-up all-in equity table", "done": 169 if "DONE" in t else (max(rows) if rows else 0), "total": 169, "unit": "hand rows", "updated": m})
    t, m = rd("solve_hu.log"); n = len(re.findall(r"push %", t))
    last = re.findall(r"^([\d.]+) push % ([\d.]+) call % ([\d.]+)", t, re.M)
    out.append({"name": "Heads-up push/fold solve (1 to 30bb)", "done": 59 if "DONE" in t else n, "total": 59, "unit": "stack sizes", "updated": m,
                "note": f"last solved {last[-1][0]}bb: SB shoves {last[-1][1]}%, BB calls {last[-1][2]}%" if last else ""})
    ok = os.path.exists("charts.html") and "DONE" in t
    out.append({"name": "Chart page", "done": 1 if ok else 0, "total": 1, "unit": "page", "updated": 0})
    t, m = rd("equity3.log"); ch = re.findall(r"chunk (\d+)/(\d+)", t)
    out.append({"name": "3-handed all-in deals (300 million)", "done": int(ch[-1][0]) if ch else 0, "total": int(ch[-1][1]) if ch else 1200, "unit": "chunks of 250k deals", "updated": m})
    t, m = rd("solve_3h.log"); n = len(re.findall(r"BTN shoves", t))
    last = re.findall(r"^([\d.]+) BTN shoves ([\d.]+)", t, re.M)
    out.append({"name": "3-handed push/fold solve (1 to 30bb)", "done": 59 if "DONE" in t else n, "total": 59, "unit": "stack sizes", "updated": m,
                "note": f"last solved {last[-1][0]}bb: button shoves {last[-1][1]}%" if last else ""})
    for lg, nm in [("solve_rj_hu.log", "Heads-up raise / re-shove charts, 8-30bb (stage 3)"), ("solve_rj_3h.log", "3-handed raise / re-shove charts, 8-30bb (stage 3)")]:
        t, m = rd(lg); n = len(re.findall(r"^\d+ (hu|3h) ", t, re.M))
        out.append({"name": nm, "done": 23 if "DONE" in t else n, "total": 23, "unit": "stack sizes", "updated": m})
    t, m = rd("stages.txt")
    for key, nm, parts in [("s4", "Dashboard hookup (stage 4)", 3), ("s5", "Simulator chart player (stage 5)", 2)]:
        n = len(re.findall(rf"^{key} ", t, re.M))
        out.append({"name": nm, "done": n, "total": parts, "unit": "steps", "updated": m,
                    "note": (re.findall(rf"^{key} (.*)$", t, re.M) or [""])[-1]})
    P = "./logs/"
    t = open(P + "spin_ft_train_tail.log").read() if os.path.exists(P + "spin_ft_train_tail.log") else ""
    o = open(P + "spin_ft_orchestrator.log").read() if os.path.exists(P + "spin_ft_orchestrator.log") else ""
    seen = re.findall(r"seen (\d+)", t); rate = re.findall(r"([\d.]+)s/rec", t)
    n = 300000 if "STAGE eval" in o or "SPIN_DONE" in o else (int(seen[-1]) if seen else 0)
    stage = re.findall(r"STAGE (\w+)", o); m = os.path.getmtime(P + "spin_ft_train_tail.log") if t else 0
    eta = f", about {(300000 - n) * float(rate[-1]) / 3600:.1f} h left" if rate and n < 300000 else ""
    out.append({"name": "Training kev4b-spin on the RTX 5090", "done": n, "total": 300000, "unit": "training spots", "updated": m,
                "note": (f"stage: {stage[-1]}" if stage else "pod starting") + eta + (" · finished" if "SPIN_DONE" in o else "")})
    out.append({"name": "Test kev4b-spin, copy it back, stop the GPU", "done": 1 if "ALL_DONE" in (open(P + "launch_spin_ft.log").read() if os.path.exists(P + "launch_spin_ft.log") else "") else 0, "total": 1, "unit": "step", "updated": 0})
    return {"stages": out, "now": time.time()}
