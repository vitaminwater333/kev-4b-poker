"""Arena dashboard on :9010. Serves index.html, /api/state (metrics), /api/hands?n=30 (recent hands), and /api/control to start/stop matches."""
import json, os, subprocess, signal
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import sys
HERE = os.path.dirname(os.path.abspath(__file__)); PORT = 9010; PROC = {"p": None, "log": None}
args = dict(zip(sys.argv[1::2], sys.argv[2::2])); PORT = int(args.get("--port", PORT)); DATA = args.get("--dir", HERE); SEATS = int(args.get("--seats", 6))
def running():
    if PROC["p"] is not None and PROC["p"].poll() is None: return True
    for pid in os.listdir("/proc"):
        if not pid.isdigit(): continue
        try: cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        except Exception: continue
        if "run.py" in cmd and "--deals" in cmd and (("--dir " + DATA) in cmd if DATA != HERE else "--dir" not in cmd): return True
    return False
def tail_hands(n):
    p = os.path.join(DATA, "hands.jsonl")
    if not os.path.exists(p): return []
    with open(p, "rb") as f:
        f.seek(0, 2); size = f.tell(); block = min(size, 400_000); f.seek(size - block); data = f.read().decode(errors="ignore")
    lines = [l for l in data.splitlines() if l.strip()][-n:]
    out = []
    for l in lines:
        try: out.append(json.loads(l))
        except Exception: pass
    return out
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.startswith("/api/state"):
            try: st = json.load(open(os.path.join(DATA, "state.json")))
            except Exception: st = {}
            st["process_running"] = running(); return self.send(200, st)
        if self.path.startswith("/api/hands"):
            n = 30
            if "n=" in self.path:
                try: n = min(200, int(self.path.split("n=")[1].split("&")[0]))
                except Exception: pass
            return self.send(200, tail_hands(n))
        return self.send(200, open(os.path.join(DATA, "index.html") if os.path.exists(os.path.join(DATA, "index.html")) else os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); d = json.loads(self.rfile.read(n) or b"{}")
        if self.path.startswith("/api/control"):
            if d.get("cmd") == "start" and not running():
                opp = d.get("opponents", "tag,tag,tag,station,random"); deals = int(d.get("deals", 200)); name = d.get("name", "match")
                if not all(k in ("tag", "station", "random", "reg80", "reg75", "rec68") for k in opp.split(",")) or len(opp.split(",")) != SEATS - 1: return self.send(400, {"error": f"opponents must be {SEATS - 1} of tag/station/random/reg80/reg75/rec68"})
                PROC["log"] = open(os.path.join(DATA, "match.log"), "a")
                PROC["p"] = subprocess.Popen([os.path.join(HERE, ".venv/bin/python"), os.path.join(HERE, "run.py"), "--deals", str(deals), "--opponents", opp, "--name", name, "--seats", str(SEATS), "--dir", DATA], cwd=HERE, stdout=PROC["log"], stderr=subprocess.STDOUT)
                return self.send(200, {"ok": True, "pid": PROC["p"].pid})
            if d.get("cmd") == "extend":
                json.dump({"deals": int(d.get("deals", 334))}, open(os.path.join(DATA, "target.json"), "w")); return self.send(200, {"ok": True, "deals": int(d.get("deals", 334))})
            if d.get("cmd") == "stop" and running():
                if PROC["p"] is not None: PROC["p"].send_signal(signal.SIGTERM)
                else: subprocess.run(["pkill", "-f", "run.py --deals.*--dir " + DATA] if DATA != HERE else ["pkill", "-f", "run.py --deals"])
                return self.send(200, {"ok": True})
            return self.send(200, {"ok": False, "running": running()})
        return self.send(404, {"error": "no such route"})
if __name__ == "__main__":
    print(f"arena on :{PORT}", flush=True); ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
