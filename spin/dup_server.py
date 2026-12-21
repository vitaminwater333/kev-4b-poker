"""Duplicate Spin & Go dashboard: GET / (page), GET /state.json. Private (?token= then cookie). Merges shards in --dir."""
import os, sys, json, glob, math, itertools
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
HERE = os.path.dirname(os.path.abspath(__file__)); args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
PORT = int(args["--port"]); DATA = args["--dir"]; TITLE = args.get("--title", "Duplicate Spin")
TOKEN = os.environ["DASH_TOKEN"]   # set a long random value; the page asks for ?token=<it> once, then uses a cookie
def ci(xs):
    n = len(xs)
    if n == 0: return None, None
    m = sum(xs) / n
    if n < 2: return m, None
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)); return m, 1.96 * sd / math.sqrt(n)
def merged():
    sts = []
    for f in sorted(glob.glob(os.path.join(DATA, "s*", "state.json"))):
        try: sts.append(json.load(open(f)))
        except Exception: pass
    if not sts: return {"empty": True}
    names = sts[0]["players"]; sets = [s for x in sts for s in x.get("sets", [])]
    m = {"players": names, "shards": len(sts), "target_hands": sum(x["target_hands"] for x in sts), "hands": sum(x["hands"] for x in sts), "tournaments": sum(x["tournaments"] for x in sts),
         "sets": len(sets), "errors": sum(x["errors"] for x in sts), "done": all(x.get("done") for x in sts), "started": min(x["started"] for x in sts),
         "live": [x["live"] for x in sts if x.get("live")][:8]}
    P = {}
    for n in names:
        wins = sum(x["wins"].get(n, 0) for x in sts); places = [sum(x["places"][n][i] for x in sts) for i in range(3)]
        bb = sum(x.get("chip_bb", {}).get(n, 0) for x in sts); hands = sum(x.get("hands_by", {}).get(n, 0) for x in sts)
        wr, wr_ci = ci([s[n]["wins"] / 6 for s in sets])
        b100, b_ci = ci([100 * s[n]["bb"] / max(s[n]["hands"], 1) for s in sets])
        P[n] = {"wins": wins, "places": places, "win_rate": wins / max(m["tournaments"], 1), "set_win_rate": wr, "win_ci": wr_ci, "bb100": 100 * bb / max(hands, 1), "bb100_ci": b_ci, "hands": hands,
                "avg_place": (places[0] + 2 * places[1] + 3 * places[2]) / max(sum(places), 1)}
        cum = []; w = 0
        for i, s in enumerate(sets): w += s[n]["wins"]; cum.append(round(w / (6 * (i + 1)), 4))
        P[n]["curve"] = cum
    m["stats"] = P
    h2h = []
    for a, b in itertools.combinations(names, 2):
        d, dci = ci([(s[a]["wins"] - s[b]["wins"]) / 6 for s in sets])
        e, eci = ci([100 * s[a]["bb"] / max(s[a]["hands"], 1) - 100 * s[b]["bb"] / max(s[b]["hands"], 1) for s in sets])
        h2h.append({"a": a, "b": b, "win_diff": d, "win_ci": dci, "bb_diff": e, "bb_ci": eci})
    m["h2h"] = h2h
    return m
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        q = parse_qs(urlparse(self.path).query); setc = (q.get("token") or [None])[0] == TOKEN
        if not (setc or f"desk={TOKEN}" in self.headers.get("Cookie", "")):
            self.send_response(403); self.end_headers(); self.wfile.write(b"Private page: open it with the link that includes the key."); return
        if urlparse(self.path).path == "/state.json": body = json.dumps(merged()).encode(); ct = "application/json"
        else: body = open(os.path.join(HERE, "dup.html"), "rb").read().replace(b"<title>Duplicate Spin</title>", f"<title>{TITLE}</title>".encode()).replace(b"Duplicate <em>Spin &amp; Go</em>", TITLE.replace("Duplicate ", "Duplicate <em>", 1).encode() + b"</em>"); ct = "text/html; charset=utf-8"
        self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Cache-Control", "no-store")
        if setc: self.send_header("Set-Cookie", f"desk={TOKEN}; Path=/; Max-Age=31536000; SameSite=Lax")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
