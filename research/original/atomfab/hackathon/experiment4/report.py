"""Generate a self-contained side-by-side replay from the archived test records."""
import csv
import json

from atomfab_gym.visualization.report_html import lattice_projection
from .analysis import LABELS
from .design import FACTORS, N, OUTPUT, SRC, read
from .environment import make_env
from .run import records

END = ("complete", "synthetic_damage", "action_limit", "exposure_budget")
EVENT = ("exchange", "unintended", "miss", "damage")


def compact(row):
    """Retain the public command, outcome and cumulative cost for every step."""
    sites = set(row["initial"])
    path = []
    for frame in row["frames"][1:]:
        dest = frame["landing"]
        if dest is not None:
            sites.remove(frame["origin"])
            sites.add(dest)
        if sorted(sites) != frame["sites"]:
            raise ValueError("Compressed replay lost a site")
        path.append([frame["origin"], frame["focus"], dest, frame["exposure"], EVENT.index(frame["event"])])
    return [END.index(row["metrics"]["termination"]), path]


def replay(root=OUTPUT):
    with make_env(1) as env:
        xy, edges = lattice_projection(env.lattice)
        design = env.design
    panels = []
    for factor in FACTORS:
        panel = []
        for record in records(root, factor):
            runs = record["runs"]
            ref = runs["planner"]
            unique = {id(r): r for r in runs.values()}
            paths = [compact(r) for r in unique.values()]
            ids = {identity: i for i, identity in enumerate(unique)}
            panel.append([str(ref["episode_seed"]), ref["initial"], [ids[id(runs[k])] for k in LABELS], paths])
        if len(panel) != N:
            raise ValueError("Incomplete panel")
        panels.append(panel)
    with (root / "summary.csv").open() as file:
        summary = list(csv.DictReader(file))
    data = dict(xy=xy.round(6).tolist(), edges=edges.tolist(), target=design.target,
                sensitive=design.sensitive, protected=design.protected, labels=LABELS,
                rates=FACTORS, panels=panels, summary=summary, price=read(root / "freeze.json")["price"])
    script = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = (SRC / "viewer.html").read_text().replace("{{dataset}}", script)
    (root / "report.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    replay()
