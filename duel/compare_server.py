"""kev4b-full vs kev4b-spin duplicate dashboard: GET / (page), GET /state.json. Private (?token= then cookie).
Reads <dir>/full/s*/state.json and <dir>/spin/s*/state.json (synced from the GPU host) and pairs the two models deal by deal.
usage: python compare_server.py --port 9016 --dir out/6max --title "6-max 100bb: kev4b-full vs kev4b-spin"
"""
import os, sys, json, glob, math, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
HERE = os.path.dirname(os.path.abspath(__file__)); args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
PORT = int(args["--port"]); DATA = args["--dir"]; TITLE = args.get("--title", "kev4b-full vs kev4b-spin")
TOKEN = os.environ["DASH_TOKEN"]   # set a long random value; the page asks for ?token=<it> once, then uses a cookie
MODELS = ("full", "spin", "merged", "merged3", "merged4")
BUCKETS = ["15-40", "40-80", "80-130", "130-220", "220+"]

def ci(xs):
    n = len(xs)
    if n == 0: return None, None
    m = sum(xs) / n
    if n < 2: return m, None
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)); return m, 1.96 * sd / math.sqrt(n)

def load(model):
    sts = []
    for f in sorted(glob.glob(os.path.join(DATA, model, "s*", "state.json"))):
        try: sts.append(json.load(open(f)))
        except Exception: pass
    return sts

def merged():
    out = {"title": TITLE, "models": {}, "now": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    nets = {}
    for m in MODELS:
        sts = load(m)
        dn = {}; bb = {}; target = 0; rate = 0.0; errs = 0; running = False; updated = None; stacks = None; opp = None
        for s in sts:
            dn.update({int(k): v for k, v in s.get("deal_nets", {}).items()}); target += s.get("target_deals", 0); rate += s.get("rate_hands_per_min", 0) or 0
            errs += s.get("errors", 0); running |= bool(s.get("running")); updated = max(updated or "", s.get("updated", "")); stacks = s.get("stacks"); opp = s.get("opponents")
            for k, v in s.get("by_bucket", {}).items(): b = bb.setdefault(k, {"net": 0.0, "hands": 0}); b["net"] += v["net"]; b["hands"] += v["hands"]
        nets[m] = dn; hands = 6 * len(dn)
        mean, half = ci([v / 6 * 100 for v in dn.values()])
        out["models"][m] = {"shards": len(sts), "deals": len(dn), "target_deals": target, "hands": hands, "bb100": (100 * sum(dn.values()) / hands) if hands else None,
                            "bb100_ci": half, "rate_hands_per_min": round(rate, 1), "errors": errs, "running": running, "updated": updated,
                            "by_bucket": {k: {"bb100": 100 * v["net"] / v["hands"] if v["hands"] else None, "hands": v["hands"]} for k, v in bb.items()}}
        out["stacks"] = stacks or out.get("stacks"); out["opponents"] = opp or out.get("opponents")
    def pair(a, b):
        common = sorted(set(nets[a]) & set(nets[b])); m, h = ci([(nets[a][d] - nets[b][d]) / 6 * 100 for d in common])
        return {"a": a, "b": b, "deals": len(common), "diff_bb100": m, "diff_ci": h}
    out["pairs"] = [pair("merged4", "full"), pair("merged4", "merged3"), pair("merged3", "full"), pair("merged", "full"), pair("full", "spin")]
    out["paired"] = out["pairs"][4]                                        # kept for older pages
    order = sorted(set().union(*[set(nets[m]) for m in MODELS])); cum = {m: [0.0, 0] for m in nets}; curve = []
    for i, d in enumerate(order):                                          # cumulative bb/100 per model over the deals it has played, in deal order
        row = [i + 1]
        for m in MODELS:
            if d in nets[m]: cum[m][0] += nets[m][d]; cum[m][1] += 1
            row.append(round(100 * cum[m][0] / (6 * cum[m][1]), 2) if cum[m][1] else None)
        if i % max(1, len(order) // 300) == 0 or i == len(order) - 1: curve.append(row)
    out["curve"] = curve; out["buckets"] = BUCKETS
    try: out["round2"] = json.load(open(os.path.join(HERE, "round2.json")))
    except Exception: out["round2"] = None
    return out

PAGE = open(os.path.join(HERE, "compare.html"), "rb").read()
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        q = parse_qs(urlparse(self.path).query); setc = (q.get("token") or [None])[0] == TOKEN
        if not (setc or f"desk={TOKEN}" in self.headers.get("Cookie", "")):
            self.send_response(403); self.end_headers(); self.wfile.write(b"Private page: open it with the link that includes the key."); return
        if urlparse(self.path).path == "/state.json": body = json.dumps(merged()).encode(); ct = "application/json"
        else: body = PAGE.replace(b"__TITLE__", TITLE.encode()); ct = "text/html; charset=utf-8"
        self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Cache-Control", "no-store")
        if setc: self.send_header("Set-Cookie", f"desk={TOKEN}; Path=/; Max-Age=31536000; SameSite=Lax")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
