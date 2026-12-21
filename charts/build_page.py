import json, os
def pf_spot(group, label, tab, mx, pct, verb):
    acts = ["fold", "shove" if verb == "shoves" else "call"]
    return {"group": group, "label": label, "acts": acts, "grid": sorted(float(k) for k in tab),
            "tab": {f"{float(k):g}": [[round(1 - p, 3), p] for p in v] for k, v in tab.items()}, "max": mx,
            "pct": {f"{float(k):g}": v for k, v in pct.items()}}
hu = json.load(open("hu_pushfold.json")); spots = []
spots.append(pf_spot("Push/fold, heads-up", "SB: shove", hu["push"], hu["push_max"], {k: v[0] for k, v in hu["pct"].items()}, "shoves"))
spots.append(pf_spot("Push/fold, heads-up", "BB: call a shove", hu["call"], hu["call_max"], {k: v[1] for k, v in hu["pct"].items()}, "calls"))
if os.path.exists("3h_pushfold.json"):
    t = json.load(open("3h_pushfold.json"))
    for key, lab, verb in [("btn_push", "Button: shove", "shoves"), ("sb_call", "SB: call the button's shove", "calls"), ("bb_call", "BB: call the button's shove (SB folded)", "calls"), ("bb_overcall", "BB: call two all-ins", "calls")]:
        spots.append(pf_spot("Push/fold, 3-handed", lab, t[key], t[key + "_max"], t[key + "_pct"], verb))
RJ = {"hu": ("Raise charts, heads-up", {"sb_open": "SB: open", "bb_vs_raise": "BB: facing a min-raise", "sb_vs_3bet": "SB: raised, BB re-shoved", "bb_vs_shove": "BB: facing a shove"}),
      "3h": ("Raise charts, 3-handed", {"btn_open": "Button: open", "sb_vs_btn_raise": "SB: button min-raised", "bb_vs_btn_raise": "BB: button min-raised, SB folded",
             "bb_vs_sb_3bet": "BB: button raised, SB re-shoved", "btn_vs_sb_3bet": "Button: SB re-shoved, BB folded", "btn_vs_bb_3bet": "Button: BB re-shoved",
             "btn_vs_sb_3bet_bb_call": "Button: SB re-shoved, BB called", "sb_vs_btn_shove": "SB: button shoved", "bb_vs_btn_shove": "BB: button shoved, SB folded", "bb_vs_two_allins": "BB: two all-ins",
             "sb_open": "SB: button folded", "bb_vs_sb_raise": "BB: SB min-raised", "bb_vs_sb_shove": "BB: SB shoved", "sb_vs_3bet": "SB: raised, BB re-shoved"})}
C2 = None
for tag, (group, names) in RJ.items():
    if not os.path.exists(f"rj_{tag}.json"): continue
    d = json.load(open(f"rj_{tag}.json"))
    import numpy as np
    C = np.load("equity2.npz")["C"]; comb = C.sum(1) / C.sum()
    for key, lab in names.items():
        nd = d["nodes"].get(key)
        if not nd or not nd["by_stack"]: continue
        tab = {f"{float(k):g}": v for k, v in nd["by_stack"].items()}
        pct = {s: " · ".join(f"{a} {100 * float((np.array(rows)[:, i] * comb).sum()):.0f}%" for i, a in enumerate(nd["acts"])) for s, rows in tab.items()}
        spots.append({"group": group, "label": lab, "acts": nd["acts"], "grid": sorted(float(k) for k in tab), "tab": tab, "max": None, "pct": pct})
DATA = {"classes": hu["classes"], "spots": spots}
html = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Spin Charts</title>
<style>
:root{--bg:#f6f7f5;--ink:#1d2320;--mut:#5d6862;--line:#d5dbd6;--off:#e9ece9;--shove:#1f7a4d;--call:#2a5fa8;--raise:#b7791f;--fold:#e9ece9}
@media (prefers-color-scheme:dark){:root{--bg:#141816;--ink:#e6ebe7;--mut:#98a39c;--line:#2d3531;--off:#1f2522;--shove:#3fae74;--call:#5a8fdb;--raise:#d69e2e;--fold:#1f2522}}
body{background:var(--bg);color:var(--ink);font:15px/1.45 -apple-system,system-ui,sans-serif;margin:0;padding:24px 16px}
main{max-width:780px;margin:0 auto}h1{font-size:22px;margin:0 0 4px}p{color:var(--mut);margin:6px 0 14px}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:14px 0}
button{font:inherit;font-size:13px;padding:6px 11px;border:1px solid var(--line);background:var(--off);color:var(--ink);border-radius:8px;cursor:pointer}
button.on{background:var(--ink);color:var(--bg)}
input[type=range]{flex:1;min-width:180px}.big{font-size:28px;font-weight:700;font-variant-numeric:tabular-nums;min-width:90px}
.grid{display:grid;grid-template-columns:repeat(13,1fr);gap:2px;max-width:640px}
.c{aspect-ratio:1;display:flex;flex-direction:column;align-items:center;justify-content:center;border-radius:4px;background:var(--off);font-size:clamp(8px,1.9vw,13px);font-weight:600;line-height:1.1;position:relative;overflow:hidden}
.c small{font-weight:400;font-size:.78em;opacity:.9}.c.dark{color:#fff}
.c .mixbar{position:absolute;left:0;right:0;bottom:0;height:18%;display:flex}.c .mixbar i{display:block;height:100%}
.stat{color:var(--mut);font-variant-numeric:tabular-nums}
#tabs .grp{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:8px 0}#tabs .gl{font-weight:700;width:100%;font-size:13px;color:var(--mut);text-transform:uppercase;letter-spacing:.06em;margin-top:6px}
.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--mut);font-size:13px;margin:10px 0}.legend span::before{content:"";display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px;background:var(--k)}
ul{color:var(--mut);padding-left:20px}
</style></head><body><main>
<h1>Spin &amp; Go short-stack charts</h1>
<p>Nash equilibrium charts for 3-handed and heads-up play, no antes, winner-take-all. Pick the spot, then drag to the <b>effective</b> stack in big blinds: the smallest stack still in the hand. Charts assume roughly equal stacks.</p>
<div id="tabs"></div>
<div class="bar"><span class="big" id="sv"></span><input type="range" id="st" min="0" max="0" step="1"><span class="stat" id="pc"></span></div>
<div class="legend"><span style="--k:var(--raise)">min-raise to 2bb</span><span style="--k:var(--shove)">shove all-in</span><span style="--k:var(--call)">call</span><span style="--k:var(--line)">fold</span></div>
<div id="g" class="grid"></div>
<p>Each cell is coloured by the chart's main play. The strip along the bottom shows the mix when the chart splits its play. In the push/fold charts, the small number is the largest stack at which the hand still shoves or calls. In the raise charts, it is how often the main play is chosen. Suited hands are above the diagonal, offsuit below.</p>
<ul><li>Push/fold charts assume only shove or fold. Raise charts add the min-raise: open fold, min-raise or shove, then fold, call or re-shove against a min-raise. Limping is not included.</li>
<li>In the raise charts, a called min-raise goes to the flop and is valued by equity with a position edge. That part is an approximation, not a full post-flop solve.</li>
<li>These are unexploitable ranges, not maximum profit. Against players who fold too much, shove wider. Against players who call too much, shove tighter.</li></ul>
</main><script>
const D=__DATA__;const R="AKQJT98765432";let cur=D.spots[0];const COL={raise:"var(--raise)",shove:"var(--shove)",call:"var(--call)",fold:"var(--line)"};
const st=document.getElementById("st");
function setGrid(keep){const g=cur.grid;st.max=g.length-1;let i=g.indexOf(keep);if(i<0){i=0;for(let k=0;k<g.length;k++)if(Math.abs(g[k]-keep)<Math.abs(g[i]-keep))i=k}st.value=i}
function tabs(){const t=document.getElementById("tabs");t.innerHTML="";const gs=[...new Set(D.spots.map(s=>s.group))];
for(const g of gs){const row=document.createElement("div");row.className="grp";row.innerHTML='<span class="gl">'+g+'</span>';
for(const sp of D.spots.filter(s=>s.group==g)){const b=document.createElement("button");b.textContent=sp.label;if(sp===cur)b.className="on";b.onclick=()=>{const S=cur.grid[st.value];cur=sp;setGrid(S);tabs();draw()};row.appendChild(b)}t.appendChild(row)}}
function name(r,c){return r==c?R[r]+R[c]:r<c?R[r]+R[c]+"s":R[c]+R[r]+"o"}
function draw(){const S=cur.grid[st.value],key=String(S),tab=cur.tab[key];
document.getElementById("sv").textContent=S+" bb";const pc=cur.pct[key];
document.getElementById("pc").textContent=typeof pc=="number"?(cur.acts[1]=="shove"?"shoves ":"calls ")+pc+"% of hands":pc;
const g=document.getElementById("g");g.innerHTML="";
for(let r=0;r<13;r++)for(let c=0;c<13;c++){const h=name(r,c),k=D.classes.indexOf(h),row=tab[k];let top=0;row.forEach((v,i)=>{if(v>row[top])top=i});
const a=cur.acts[top],d=document.createElement("div");d.className="c"+(a!="fold"?" dark":"");d.style.background=COL[a];
let sub=cur.max?(cur.max[h]==null?"-":cur.max[h]):(a=="fold"&&row[top]>.95?"":Math.round(row[top]*100)+"%");
let mix="";if(row[top]<.95){mix='<span class="mixbar">'+row.map((v,i)=>`<i style="width:${v*100}%;background:${COL[cur.acts[i]]}"></i>`).join("")+"</span>"}
d.innerHTML=h+"<small>"+sub+"</small>"+mix;d.title=h+" at "+S+"bb: "+cur.acts.map((x,i)=>x+" "+Math.round(row[i]*100)+"%").join(", ");g.appendChild(d)}}
st.oninput=draw;setGrid(10);tabs();draw();
</script></body></html>"""
open("charts.html", "w").write(html.replace("__DATA__", json.dumps(DATA)))
print("written", len(spots), "spots")
