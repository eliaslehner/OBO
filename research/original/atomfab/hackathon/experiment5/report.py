"""Generate one portable HTML replay using experiment 4's frozen lattice viewer."""
import argparse
import csv
import json
from pathlib import Path

from .design import FACTORS, LABELS, OUTPUT, PRICE, SRC, read
from .run import draws, records
from experiment4.environment import make_env
from experiment4.report import compact, lattice_projection

NAMES = dict(adaptive="Experiment 5 · Adaptive", exp4="Experiment 4 · Fixed price",
             exp3="Experiment 3 · Completion", uniform="Selected price throughout",
             free="Calibrated · No price", planner_two="Planner at dose 2", planner="Stock planner")


def dataset(root):
    series = draws(root)
    with make_env(1) as env:
        xy, edges = lattice_projection(env.lattice)
        design = env.design
    panels = []
    for factor in FACTORS:
        rows = []
        for _, seed, groups in records(root, series, (factor,)):
            ids = {name: j for j, g in enumerate(groups) for name in g["labels"]}
            paths = [compact(g["row"]) for g in groups]
            rows.append([str(seed), groups[0]["row"]["initial"], [ids[k] for k in LABELS], paths])
        panels.append(rows)
    with (root / "summary.csv").open(newline="") as file:
        summary = list(csv.DictReader(file))
    return dict(xy=xy.round(6).tolist(), edges=edges.tolist(), target=design.target,
                sensitive=design.sensitive, protected=design.protected, labels=LABELS,
                rates=FACTORS, panels=panels, summary=summary, price=PRICE, names=NAMES,
                prices=read(root / "prices.json"))


def replay(root):
    data = dataset(root)
    template = (SRC.parent / "experiment4/viewer.html").read_text(encoding="utf-8")
    # Keep the original lattice, keyboard controls and replay logic. Replace
    # only study-specific labels, narrative and the per-frame price readout.
    start = template.index("<details>")
    end = template.index("</details>") + len("</details>")
    template = template[:start] + """<details><summary>How to read this experiment</summary>
<p>Choose a motion rate, two methods and a scenario. A win means only one of
the two selected controllers completed the pattern. All 800 starts repeat
at each rate. The hidden rate stays fixed throughout each batch.</p>
<p>The target occupies sites 3, 11, 12 and 13. Opposite boundaries connect.
In experiment 5 the planner charges <span id="price"></span> per unit while
site 11 holds silicon. When it is empty the planner uses a price chosen
from the calibration. The displayed price applies to the next decision.</p>
<p>Results include failed attempts. The last column charges calibrated
methods for 256 probes per 800 attempts. Experiment 3 reuses previously
trained checkpoints. Historical training exposure is excluded. These
synthetic units have no physical dose conversion.</p></details>""" + template[end:]
    start = template.index("const names=")
    end = template.index("const term=", start)
    template = template[:start] + """const names=d.names;
function nextPrice(k, occupied){
  const [name,fit]=d.labels[+controls[k].value].split("-");
  if(["planner","planner_two"].includes(name))return "";
  let p=0;
  if(name==="exp4"||(name==="adaptive"&&occupied))p=d.price;
  else if(name==="adaptive"||name==="uniform"){
    p=d.prices.find(r=>r.fit===+fit&&r.factor===d.rates[+$("rate").value]).price;
  }
  return " · Next price "+p.toFixed(4);
}
""" + template[end:]
    edits = {
        "tr.learned": "tr.adaptive",
        "AtomFab · Y-risk replay": "AtomFab · Experiment 5",
        "AtomFab experiment 4 · Y-risk under uncertain motion": "Experiment 5 · Pricing exposure at sensitive site 11",
        'value="1"> <span id="size"': 'value="5"> <span id="size"',
        'd.labels.indexOf("planner")': 'd.labels.indexOf("exp4-1")',
        'cost+" exposure"': 'cost+" exposure"+(n===path.length?"":nextPrice(k,sites.has(11)))',
        "Calibrated rows average five fits.": "Each learned method averages five fits.",
        "{{dataset}}": json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
    }
    for old, new in edits.items():
        if template.count(old) != 1:
            raise ValueError(f"Viewer template changed near {old[:40]}")
        template = template.replace(old, new)
    (root / "report.html").write_text(template, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    replay(parser.parse_args().root)
