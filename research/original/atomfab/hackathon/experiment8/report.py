"""Build the standalone paired replay for all primary physical-rate episodes."""
import base64
import gzip
import json
from itertools import product

import numpy as np

from . import OUT, SCENARIOS, TASKS
from .analysis import FITS, trajectories
from .policy import geometry


LABELS = {
    "ctmc_planner": "CTMC planner", "phys_rl": "Physical RL", "dose_aware": "Dose-aware",
    "greedy_1s": "Greedy 1 s", "greedy_5s": "Greedy 5 s", "greedy": "Greedy 10 s",
    "random": "Random", "oracle_ctmc": "Oracle CTMC",
}
CONTROLLERS = [(m, f) for m, fits in FITS.items() for f in fits]


def sheet(row):
    """Move the periodic cut away from the target and rotate for a landscape view."""
    lattice = geometry(len(row["xy"]))
    xy = np.array(row["xy"])
    box = lattice.box[:2]
    shift = []
    for dim, count in enumerate([lattice.nx, lattice.ny]):
        choices = np.arange(count) * box[dim]/count
        goal = xy[row["target"], dim]
        cost = (((goal[:, None] + choices) % box[dim] - box[dim]/2)**2).sum(axis=0)
        shift.append(choices[cost.argmin()])
    points = ((xy + shift) % box)[:, ::-1] * 38 + 18
    return dict(xy=points.round(2).tolist(), edges=lattice.edges.tolist(),
                box=(box[::-1] * 38).round(2).tolist(), initial=row["initial"],
                target=row["target"], protected=row["protected"])


def compact(row):
    trial = row["trial"]
    frames = [[s[k] for k in ("src", "dest", "requested_s", "dwell_s", "electrons",
                              "si", "hazards", "vacancy", "events", "distance", "backjump")]
              for s in row["steps"]]
    return json.dumps([trial["complete"], trial["damage"], trial["termination"], frames],
                      separators=(",", ":"), allow_nan=False).encode()


def payload(folder):
    # Store seeds as strings to keep all 63 bits in JavaScript.
    keys = list(product(TASKS, range(2), SCENARIOS))
    cells, data = {}, {key: {} for key in keys}
    for row in trajectories(folder):
        trial = row["trial"]
        if trial["panel"] != "primary":
            continue
        key = tuple(trial[k] for k in ("task", "variant", "scenario"))
        if key not in cells:
            cells[key] = sheet(row)
        if any(cells[key][name] != row[name] for name in ("initial", "target", "protected")):
            raise ValueError(f"Different layout within {key}")
        index, seed = trial["index"], str(trial["seed"])
        paths = data[key].setdefault(index, [seed] + [None]*len(CONTROLLERS))
        pos = 1 + CONTROLLERS.index((trial["method"], trial["fit"]))
        if paths[0] != seed or paths[pos] is not None:
            raise ValueError("Unpaired or repeated trajectory")
        paths[pos] = compact(row)

    embedded = {}
    for key in keys:
        if set(data[key]) != set(range(100)):
            raise ValueError("Missing or unexpected scenario indices")
        episodes = []
        for i in range(100):
            seed, *paths = data[key][i]
            if None in paths:
                raise ValueError("Missing trajectory")
            episodes.append(b'[' + json.dumps(seed).encode() + b',' + b','.join(paths) + b']')
        blob = gzip.compress(b'[' + b','.join(episodes) + b']', compresslevel=6, mtime=0)
        embedded["/".join(map(str, key))] = dict(**cells[key], blob=base64.b64encode(blob).decode())
    names = [LABELS[m] + (f" · {fit}" if fit else "") for m, fit in CONTROLLERS]
    return dict(names=names, cells=embedded)


def replay(folder=OUT):
    data = json.dumps(payload(folder), ensure_ascii=False, separators=(",", ":"))
    html = HTML.replace("@DATA@", data.replace("<", r"\u003c")).replace("@SCRIPT@", SCRIPT)
    (folder / "report.html").write_text(html, encoding="utf-8", newline="\n")


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AtomFab · Physical beam replay</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#143449;background:#f5f8f9;font:16px/1.45 system-ui,sans-serif;
 font-variant-numeric:tabular-nums;--line:#cbd9df;--teal:#006b65;--muted:#496576}
main{width:min(1140px,95vw);margin:1.55rem auto 3rem}
header,.row,.group,.readout,.legend,.metrics{display:flex;align-items:center;gap:.55rem;flex-wrap:wrap}
header,.row,.readout{justify-content:space-between}
h1,h2,p{margin:0}h1{font-size:clamp(1.6rem,3vw,2.1rem);letter-spacing:-.04em}h2{font-size:1.18rem;letter-spacing:-.02em}
small,.hint,.readout,.legend{color:var(--muted);font-size:.87rem}
small{font-weight:650}header small{color:var(--teal)}
label{display:flex;align-items:center;gap:.42rem;font-size:.88rem;font-weight:600}
input,button,select{background:white;border:1px solid #aebfc8;border-radius:6px;color:inherit;
 font:inherit;font-weight:500;min-height:2.25rem;padding:.3rem .6rem;accent-color:var(--teal)}
button,select,input[type="range"],summary{cursor:pointer}button{font-size:.88rem}
:focus-visible{outline:3px solid #8166ad;outline-offset:2px}
button:disabled{opacity:.42;cursor:default}button:hover:enabled{background:#e2eeed}
input[type="number"]{width:4.7em}#filters{margin:1.1rem 0 .65rem}
.panel{border:1px solid var(--line);border-radius:11px;background:white;overflow:clip}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
article{padding:.86rem 1rem .7rem}article+article{border-left:1px solid var(--line)}
.status{font-size:.94rem;color:var(--teal);font-weight:650}.failed{color:#ac3614}
.metrics{justify-content:space-between;padding-top:.45rem;color:var(--muted);font-size:.9rem}
.metrics b{font-size:1.03rem;color:#143449}
svg{display:block;width:100%;height:clamp(255px,36vh,405px);margin:.35rem auto}
svg text{font:600 16px system-ui,sans-serif;text-anchor:middle;dominant-baseline:central}
.note{background:#f1f6f7;padding:.58rem .75rem;min-height:4.35rem;border-radius:6px}
.note p{font-size:.91rem;overflow-wrap:anywhere}.note p+p{color:var(--muted);margin-top:.18rem}
.legend{border-top:1px solid var(--line);padding:.68rem 1rem;gap:.45rem 1rem}
.legend span{display:inline-flex;align-items:center;gap:.33rem}
i{display:inline-block;width:14px;height:14px;border:2px solid #006b65;border-radius:50%}
.knock{color:#ad3023;font-size:1.4rem;line-height:.75}.aim{border-color:#993a90;border-style:dashed}
.lock{border-radius:2px;background:#d9e3e7;border-color:#637784}
#player{background:#e0edea;border-top:1px solid var(--line);padding:.7rem 1rem}
#play{background:var(--teal);color:white;min-width:5rem;border-color:var(--teal)}
#time{min-width:105px;flex:1;padding:0;min-height:1rem}
output{min-width:7rem;text-align:right;font-size:.9rem;font-weight:600}
.readout{margin:.5rem 0 1.4rem;overflow-wrap:anywhere}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;text-align:right;font-size:.91rem;white-space:nowrap}
td,th{padding:.42rem 1rem;border-bottom:1px solid #dae5e9}th:first-child{text-align:left}
tbody th{font-weight:500}thead{background:#e7eeef}tbody tr:last-child>*{border-bottom:0}
tr.active{background:#e2f2ed;color:#005d56}#about{margin:.3rem 0 .62rem}
details{margin-top:1rem;color:var(--muted);font-size:.92rem}details p{max-width:94ch;margin:.5rem 0}
summary{font-weight:650;color:#143449}[hidden]{display:none!important}
@media(max-width:750px){
 body{font-size:14px}main{margin:1rem auto 2rem}header .group{width:100%;gap:.45rem;align-items:flex-end}
 header label{flex-direction:column;align-items:flex-start;gap:.12rem}select{max-width:100%}
 .group{gap:.4rem}#filters{margin-top:.8rem}#matches{order:10}
 .grid{grid-template-columns:1fr}article+article{border-left:0;border-top:1px solid var(--line)}
 article{padding:.65rem}svg{height:clamp(200px,27vh,255px);margin:.2rem auto}
 .metrics{font-size:.81rem;gap:.25rem}.metrics b{font-size:.9rem}.note{min-height:0}
 .legend{padding:.53rem .65rem;gap:.34rem .72rem}#player{padding:.53rem .65rem;position:sticky;bottom:0}
 #time{order:10;flex-basis:100%}output{margin-left:auto;min-width:5rem}
 th,td{padding:.4rem .65rem}
}
</style></head>
<body><main>
<header><div><small>AtomFab &nbsp; / &nbsp; Experiment 8 &nbsp; / &nbsp; 60 keV · 35 pA</small>
<h1>Silicon under the beam</h1></div>
<div class="group">
<label>Target<select id="task"><option value="compact_si_dimer_v1">Dimer</option>
<option value="compact_si_trimer_v1" selected>Trimer</option><option value="silicon_chevron_v1">Chevron</option></select></label>
<label>Layout<select id="layout"><option value="0">1</option><option value="1">2</option></select></label>
<label>Interaction<select id="scenario"><option value="favorable">Favorable</option>
<option value="nominal">Nominal</option><option value="conservative" selected>Conservative</option></select></label>
</div></header>
<noscript>Enable JavaScript in a modern browser for this offline replay.</noscript>
<p id="loading" role="status">Decoding trajectories…</p>
<section id="view" hidden>
<div class="row" id="filters">
<div class="group">
<label>Episode<input id="episode" type="number" min="1" max="100" step="1" value="1"></label>
<small>of 100</small><button id="prev" aria-label="Previous episode">←</button>
<button id="next" aria-label="Next episode">→</button></div>
<div class="group"><label>Find<select id="event">
<option value="damage">Knock-on</option><option value="different">Only one finishes</option>
<option value="reverse">Back-jump</option><option value="multiple">Multiple events</option></select></label>
<button id="find">Next match</button><small id="matches" aria-live="polite"></small></div></div>
<div class="panel">
<div class="grid">
<article><div class="row"><label>A<select id="left" aria-label="Controller A"></select></label>
<span id="statusA" class="status"></span></div><div id="a"></div></article>
<article><div class="row"><label>B<select id="right" aria-label="Controller B"></select></label>
<span id="statusB" class="status"></span></div><div id="b"></div></article>
</div>
<div class="legend">
<span><i style="background:#194e72;border-color:#194e72"></i>Silicon</span><span><i></i>Goal</span>
<span><i class="aim"></i>Next aim</span><span><i class="lock"></i>Protected</span>
<span><b class="knock">×</b>Knock-on</span><span><b>Carbon</b></span>
<span><i style="background:#dcebf9;border-color:#547797"></i>Isolated</span>
<span><i style="background:#e5dcf4;border-color:#8166ad"></i>Nearby</span>
<span><i style="background:#ffdfb4;border-color:#ba6009"></i>Shared</span>
<span><i style="background:#ffcfbf;border-color:#bd523a"></i>Adjacent</span>
<span><i style="background:#ffd3e7;border-color:#ad366a"></i>Compact three</span>
</div>
<div class="group" id="player">
<button id="play">Play</button><button id="back" aria-label="Previous step">−1</button>
<button id="forward" aria-label="Next step">+1</button><button id="end">End</button>
<input id="time" type="range" min="0" max="1" step="1" value="0" aria-label="Step">
<output id="step" for="time"></output></div>
</div>
<div class="readout"><span id="seed"></span><span>Commands advance together. Each clock measures delivered dwell.</span></div>
<h2>All 100 episodes for this setting</h2>
<p class="hint" id="about">Each learned row uses one fit on the same scenario seeds. Means include all attempts.</p>
<div class="panel scroll"><table><thead><tr><th>Controller</th><th>Complete</th><th>Knock-on</th>
<th>Mean dwell (s)</th><th>Mean electrons</th><th>Mean steps</th></tr></thead><tbody id="stats"></tbody></table></div>
<details><summary>How to read the simulation</summary>
<p>Each frame shows the registered sites after the last command. A dashed purple ring marks the next beam aim.
Colored carbon atoms show their interaction classes before that exposure. Hover over a site to identify it.
Short dashed bonds cross a periodic boundary. The positions are ideal lattice coordinates.</p>
<p>The probe stays in place after an exchange until the dwell ends or irradiation stops.
A back-jump reverses the preceding exchange within that dwell. A red cross marks the carbon channel of a
modeled knock-on. The simulator stops there and leaves the vacancy geometry unresolved.</p>
<p>Both controllers start with the same layout and random seed. Different choices can consume randomness at
different rates. The shorter replay holds its last frame. “Next match” looks for an event in either panel.
Dose-aware and Oracle CTMC can use the configured interaction factors. The planner and learned policy
choose commands without the scenario label. The three settings are sensitivity assumptions.</p>
</details></section></main>
<script id="data" type="application/json">@DATA@</script>
<script>@SCRIPT@</script>
</body></html>"""

SCRIPT = r"""
"use strict";
const $=id=>document.getElementById(id);
const {names,cells}=JSON.parse($("data").textContent);
const controls=[$("left"),$("right")], selected=()=>controls.map(c=>Number(c.value));
const pair=row=>selected().map(i=>row[i+1]);
const hazard={
  isolated:["#dcebf9","#547797"], nearby:["#e5dcf4","#8166ad"], shared:["#ffdfb4","#ba6009"],
  adjacent:["#ffcfbf","#bd523a"], compact_three:["#ffd3e7","#ad366a"]
};
const num=n=>Math.round(n).toLocaleString("en-US");
const name=k=>k?.replaceAll("_"," ")||"";
let sheet,rows,current=0,hits=[],timer,revision=0,bonds;

function bond([i,j]){
  const [x,y]=sheet.xy[i],[a,b]=sheet.xy[j],[w,h]=sheet.box;
  const u=Math.round((a-x)/w)*w,v=Math.round((b-y)/h)*h;
  const line=(x1,y1,x2,y2,wrap)=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"
    stroke="#b6c8cf" stroke-width="2.7" stroke-dasharray="${wrap?'4 5':'none'}"/>`;
  if(!u&&!v) return line(x,y,a,b,false);
  const dx=(a-x-u)*.55,dy=(b-y-v)*.55;
  return line(x,y,x+dx,y+dy,true)+line(a,b,a-dx,b-dy,true);
}

function lattice(si,next,lost){
  const [w,h]=sheet.box;
  let s=bonds;
  sheet.xy.forEach(([x,y],i)=>{
    const silicon=si.includes(i),goal=sheet.target.includes(i),lock=sheet.protected.includes(i);
    const kind=next?.[6][i],aim=next?.[1]===i,ko=lost===i;
    const label=[i,silicon?"Si":"C",name(kind),goal?"goal":"",lock?"protected":"",aim?"aim":"",ko?"modeled knock-on":""];
    s+=`<g transform="translate(${x} ${y})"><title>${label.filter(v=>v!=="").join(" · ")}</title>`;
    if(goal) s+='<circle r="19.5" fill="#fff" stroke="#006b65" stroke-width="3"/>';
    if(aim) s+='<circle r="24" fill="none" stroke="#993a90" stroke-dasharray="6 4" stroke-width="3"/>';
    if(ko) s+='<path d="M-11 -11 L11 11 M-11 11 L11 -11" stroke="#ad3023" stroke-width="6" stroke-linecap="round"/>';
    else{
      const [fill,stroke]=silicon?["#194e72","#194e72"]:hazard[kind]||["white","#9db0b9"];
      const active=goal||kind||silicon||aim||lock;
      s+=lock?'<rect x="-15" y="-15" width="30" height="30" rx="3" fill="#d9e3e7" stroke="#637784" stroke-width="2"/>':
        `<circle r="${active?15:6}" fill="${fill}" stroke="${stroke}" stroke-width="2"/>`;
      if(active) s+=`<text y=".5" fill="${silicon?'white':'#143449'}">${i}</text>`;
    }
    s+="</g>";
  });
  return `<svg viewBox="0 0 ${w+36} ${h+36}" role="img" aria-label="Silicon at ${si.join(', ')}">${s}</svg>`;
}

function totals(frames){
  return frames.reduce(([t,e],f)=>[t+f[3],e+f[4]],[0,0]);
}
function result([a,b,type,realized]){
  return type==="modeled knock-on"?"Knock-on at "+b:`${a} → ${b}${realized?"":" (rejected)"}`;
}
function render([complete,damaged,reason,frames],side,t){
  const k=Math.min(t,frames.length),last=frames[k-1],next=frames[k],si=last?.[5]||sheet.initial;
  const [seconds,electrons]=totals(frames.slice(0,k));
  const finished=$("status"+side.toUpperCase());
  finished.textContent=next?(k?"Building":"Ready"):complete?"Complete":damaged?"Knock-on":name(reason);
  finished.className="status"+(!next&&!complete?" failed":"");
  const covered=si.filter(i=>sheet.target.includes(i)).length;
  const event=last?(last[8].map(result).join(" · ")||"No event")+(last[10]?" · Back-jump":""):"";
  const detail=last?`${last[3].toFixed(2)} s · ${event}`:"Start · Si at "+si.join(", ");
  const upcoming=next?`Next · ${next[0]} → ${next[1]} · ${next[2]} s · ${name(next[6][next[1]])} carbon`:
    damaged?"Modeled site loss · vacancy unresolved":`Stopped after ${k} commands`;
  $(side).innerHTML=`<div class="metrics"><span>Goal <b>${covered}/${sheet.target.length}</b></span>
    <span>Dwell <b>${seconds.toFixed(2)} s</b></span><span>Electrons <b>${num(electrons)}</b></span></div>
    ${lattice(si,next,last?.[7])}<div class="note"><p><b>${detail}</b></p><p>${upcoming}</p></div>`;
}

function table(){
  $("stats").innerHTML=names.map((method,i)=>{
    const sums=[0,0,0,0,0];
    for(const row of rows){
      const [c,d,,frames]=row[i+1];
      [c,d,...totals(frames),frames.length].forEach((value,k)=>sums[k]+=value);
    }
    const [c,d,t,e,n]=sums.map(v=>v/rows.length);
    const values=[Math.round(100*c)+"%",Math.round(100*d)+"%",t.toFixed(2),num(e),n.toFixed(2)];
    return `<tr class="${selected().includes(i)?'active':''}"><th scope="row">${method}</th>`+
      values.map(x=>`<td>${x}</td>`).join("")+"</tr>";
  }).join("");
}
function match(row){
  const trials=pair(row);
  switch($("event").value){
    case "damage": return trials.some(path=>path[1]);
    case "different": return trials[0][0]!==trials[1][0];
    case "reverse": return trials.some(path=>path[3].some(f=>f[10]));
    case "multiple": return trials.some(path=>path[3].some(f=>f[8].length>1));
  }
}
function search(){
  hits=[];
  rows.forEach((row,i)=>{if(match(row)) hits.push(i)});
  $("matches").textContent=hits.length+" found";
  $("find").disabled=!hits.length;
}
function stop(){clearInterval(timer);timer=null;$("play").textContent="Play"}
function draw(t){
  const last=Number($("time").max);
  t=Math.min(last,Math.max(0,Number(t)));
  $("time").value=t;
  $("step").textContent=`Step ${t} / ${last}`;
  $("back").disabled=t===0;
  $("forward").disabled=$("end").disabled=t===last;
  $("play").disabled=!last;
  if(t===last) stop();
  pair(rows[current]).forEach((path,i)=>render(path,i?"b":"a",t));
}
function episode(index){
  stop();
  current=(index+rows.length)%rows.length;
  const row=rows[current];
  $("episode").value=current+1;
  $("time").max=Math.max(...pair(row).map(p=>p[3].length));
  $("seed").textContent=`Seed ${row[0]} · Target sites ${sheet.target.join(", ")}`;
  draw(0);
}
function refresh(){search();table();episode(current)}
async function load(){
  const rev=++revision;
  stop();$("view").hidden=true;$("loading").hidden=false;
  $("loading").textContent="Decoding trajectories…";
  try{
    if(typeof DecompressionStream==="undefined") throw Error("Use a current browser with gzip support.");
    const cell=cells[["task","layout","scenario"].map(k=>$(k).value).join("/")];
    const bytes=Uint8Array.from(atob(cell.blob),ch=>ch.charCodeAt(0));
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const data=await new Response(stream).json();
    if(rev!==revision) return;
    sheet=cell;rows=data;current=0;bonds=sheet.edges.map(bond).join("");
    refresh();$("loading").hidden=true;$("view").hidden=false;
  }catch(err){
    if(rev===revision) $("loading").textContent="Cannot load replay. "+err.message;
  }
}
controls.forEach((c,i)=>{
  names.forEach((n,j)=>c.add(new Option(n,j)));
  c.value=String(i?names.indexOf("Dose-aware"):0);
  c.onchange=refresh;
});
for(const k of ["task","layout","scenario"]) $(k).onchange=load;
$("episode").onchange=()=>episode(Math.max(0,Math.min(rows.length-1,Math.trunc($("episode").value)-1)));
$("prev").onclick=()=>episode(current-1);
$("next").onclick=()=>episode(current+1);
$("event").onchange=search;
$("find").onclick=()=>{if(hits.length)episode(hits.find(i=>i>current)??hits[0])};
$("time").oninput=()=>{stop();draw($("time").value)};
$("back").onclick=()=>{stop();draw(Number($("time").value)-1)};
$("forward").onclick=()=>{stop();draw(Number($("time").value)+1)};
$("end").onclick=()=>draw($("time").max);
$("play").onclick=()=>{
  if(timer) return stop();
  if(Number($("time").value)>=Number($("time").max)) draw(0);
  $("play").textContent="Pause";timer=setInterval(()=>draw(Number($("time").value)+1),700);
};
const ready=load();
"""


if __name__ == "__main__":
    replay()
