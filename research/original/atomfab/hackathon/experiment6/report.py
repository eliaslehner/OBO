"""Build a self-contained replay of the two Y placements."""
import argparse
import csv
import json
from pathlib import Path

from .run import CASES, LABELS, OUTPUT, declaration, records
from atomfab_gym.environments.lattice import Lattice
from experiment4.report import compact, lattice_projection

VIEWER = Path(__file__).parents[1] / "experiment4/viewer.html"
PLACEMENTS = {"original": "Original · 11 on an arm", "centered": "New · 11 at the center"}
NAMES = dict(risk="Completion minus damage", completion="Completion only",
             planner_two="Planner at dose 2")


def dataset(root):
    with (root / "summary.csv").open(newline="", encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    panels = {}
    for case in CASES:
        plan = declaration(case)
        rows = []
        for seed, groups in records(root, case):
            ids = {name: j for j, g in enumerate(groups) for name in g["labels"]}
            paths = [compact(g["row"]) for g in groups]
            rows.append([str(seed), groups[0]["row"]["initial"], [ids[k] for k in LABELS], paths])
        stats = [r for r in summary if r["case"] == case]
        if len(rows) != plan.episodes or sorted(r["method"] for r in stats) != sorted(LABELS):
            raise ValueError(f"Incomplete replay for {case}")
        panels[case] = dict(name=PLACEMENTS[case], target=plan.structure.target, rows=rows, stats=stats)
    # Both placements use the same sheet and the same sensitive and protected sites.
    design = declaration("original").structure
    xy, edges = lattice_projection(Lattice(design.nx, design.ny))
    return dict(xy=xy.round(6).tolist(), edges=edges.tolist(), sensitive=design.sensitive,
                protected=design.protected, labels=LABELS, names=NAMES, panels=panels)


def replay(root=OUTPUT):
    html = VIEWER.read_text(encoding="utf-8")

    # Keep the frozen lattice drawing, player and navigation from experiment 4.
    def section(start, end, replacement):
        nonlocal html
        i = html.index(start)
        html = html[:i] + replacement + html[html.index(end, i):]

    section("<header>", "</header>", """<header><div><h1>Where should the Y sit?</h1>
<p>Experiment 6 · At least 85% exact completion and less than 10% damage</p></div>
<label>Placement <select id="placement"></select></label>""")
    section("<details>", "</details>", """<details><summary>How to read this experiment</summary>
<p>Moving the center from site 12 to site 11 changes both the target and the
distribution of starting sites. Sites 4 and 11 stay sensitive. Site 6 stays protected.
Opposite boundaries connect.</p>
<p>Within each placement, the controllers share each start and random seed.
A win means only one of the two controllers completed the Y. Both learned
controllers use the same five transition models from experiment 3. One rewards
completion and penalizes damage equally. The other only rewards completion.</p>
<p>All averages include failures. Exposure is measured in synthetic units.
The last column checks the two targets against the observed percentages.</p>
""")
    section("const names=", "const term=", "const names=d.names;\n")
    section("const controls=", "const getPaths=", """const controls=[$("left"),$("right")];
let timer=null, size;
controls.forEach((el,k)=>d.labels.forEach((name,i)=>
  el.add(new Option((k?"B. ":"A. ")+names[name],i))));
Object.entries(d.panels).forEach(([key,p])=>$("placement").add(new Option(p.name,key)));
$("placement").value="centered";
$("left").value=d.labels.indexOf("risk");
$("right").value=d.labels.indexOf("completion");
const active=()=>d.panels[$("placement").value];
const panel=()=>active().rows;
""")
    section("  const rate=", "function stop()", """  const p=active();
  $("scope").textContent=p.name+" · Target sites "+p.target.join(", ")+" · "+size.toLocaleString("en")+" paired scenarios";
  $("results").innerHTML=p.stats.map(s=>{
    const pass=+s.completion_pct>=85 && +s.damage_pct<10;
    const cells=["completion_pct","accuracy_pct","damage_pct","actions","exposure"].map((key,i)=>
      "<td>"+decimal.format(+s[key])+(i<3?"%":"")+"</td>").join("");
    return '<tr class="'+s.method+'"><th scope="row">'+names[s.method]+'</th>'+cells+
      '<td>'+(pass?"Yes":"No")+'</td></tr>';
  }).join("");
}
""")
    data = dataset(root)
    # Open on a real difference so that the first replay illustrates the tradeoff.
    example = next((i for i, (_, _, ids, paths) in enumerate(data["panels"]["centered"]["rows"], 1)
                    if paths[ids[0]][0] == 0 and paths[ids[1]][0] == 1), 1)
    edits = {
        'value="1"> <span id="size"': f'value="{example}"> <span id="size"',
        "AtomFab · Y-risk replay": "AtomFab · Experiment 6",
        "tr.learned": "tr.risk",
        "Next win for B</button>": 'Next win for B</button><button id="damage">Next damage only for B</button>',
        "function findWin(side)": "function findWin(side,outcome=0)",
        "paths[side][0]===0&&paths[1-side][0]!==0": "paths[side][0]===outcome&&paths[1-side][0]!==outcome",
        "No such win for this pair.": "No such outcome for this pair.",
        '$("loss").onclick=()=>findWin(1);': '$("loss").onclick=()=>findWin(1);$("damage").onclick=()=>findWin(1,1);',
        "<th>With probes</th>": "<th>Both goals</th>",
        "d.target.includes(i)": "active().target.includes(i)",
        'function reset(){': '''function reset(){
  size=panel().length;$("case").max=size;$("size").textContent="of "+size;''',
        '$("rate"),...controls': '$("placement"),...controls',
        "{{dataset}}": json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
    }
    for old, new in edits.items():
        if html.count(old) != 1:
            raise ValueError(f"Viewer template changed near {old}")
        html = html.replace(old, new)
    (root / "report.html").write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    replay(parser.parse_args().root)
