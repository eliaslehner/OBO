"""Independent accounting from the submitted frames. No simulator or model fit."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import io
import json
from math import sqrt
from pathlib import Path
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation"
N = 4000
GOAL = {1, 3, 5, 9}
NAMES = ("policy", "dose_aware", "greedy", "random")


def read():
    with zipfile.ZipFile(ROOT / "submission/fabrication.zip") as z:
        return json.loads(z.read("report.json"))


def geometry():
    # Same 3 x 2 periodic cell as the Y viewer. Put the cut away from hops in episodes 4 and 5.
    raw = (ROOT / "web/replay-data.js").read_text(encoding="utf-8")
    xy = json.loads(raw.split(" = ")[1].strip().rstrip(";"))["y"]["xy"]
    length = xy[1][1] - xy[0][1]
    return [((x / length + sqrt(3)) % (3 * sqrt(3)), y / length) for x, y in xy]


def trial(row, links):
    frames, m = row["frames"], row["metrics"]
    assert m["valid"] and m["initial_distance"] == 3
    sites = list(frames[0]["sites_by_slot"])
    assert sorted(sites) == frames[0]["sites"] == row["initial"] and len(set(sites)) == 4
    cost = damage = 0
    for step, f in enumerate(frames[1:], 1):
        a, b = f["origin"], f["requested_site"]
        dose = f["step_exposure"]
        assert sites[f["slot"]] == a and b == f["focus"] and b not in sites and b != 6
        assert (a, b) in links and dose == f["requested_exposure"] in (1, 2, 3)
        assert f["action"] == 9*f["slot"] + 3*f["neighbor"] + dose - 1
        cost += dose
        assert cost == f["exposure"] <= 32 and f["remaining_exposure"] == 32 - cost
        assert f["remaining_actions"] == 18 - step >= 0
        event, dest = f["event"], f["landing"]
        if event in ("exchange", "unintended"):
            assert (dest == b) == (event == "exchange")
            assert (a, dest) in links and dest not in sites and dest != 6
            sites[f["slot"]] = dest
        else:
            assert event in ("damage", "miss") and dest is None
            if event == "damage":
                damage += 1
                assert step == len(frames) - 1
        assert f["sites_by_slot"] == sites and f["sites"] == sorted(sites)
    assert sorted(sites) == row["final"]
    result = (int(set(sites) == GOAL), len(GOAL.intersection(sites))*25, damage, cost, len(frames)-1)
    assert result == tuple(m[key] for key in ("exact_completion", "accuracy_pct", "damage_events",
                                               "exposure", "actions"))
    return result


def summarize(data):
    xy = geometry()
    links = {(i,j) for i,(x,y) in enumerate(xy) for j,(u,v) in enumerate(xy)
             if abs(min(abs(x-u), 3*sqrt(3)-abs(x-u))**2 + min(abs(y-v), 6-abs(y-v))**2 - 1) < 1e-4}
    assert len(links) == 72
    assert data["evaluation_seed"] == 7342332798894398940
    assert data["baseline_policy_seeds"] == list(range(N))
    seeds = [int(s.generate_state(1, dtype=np.uint64)[0])
             for s in np.random.SeedSequence(data["evaluation_seed"]).spawn(N)]
    runs = data["runs"]
    starts = [tuple(r["initial"]) for r in runs["policy"]]
    assert set(runs) == set(NAMES) and len(set(starts)) == 200 and len(set(seeds)) == N
    table = [["controller","trials","starts","complete","completion_pct","accuracy_pct","damaged",
              "damage_pct","exposure","shots"]]
    outcomes = {}
    for name in NAMES:
        assert [r["episode_seed"] for r in runs[name]] == seeds
        assert [tuple(r["initial"]) for r in runs[name]] == starts
        values = np.asarray([trial(r, links) for r in runs[name]])
        outcomes[name] = values
        wins, acc, damage, cost, shots = map(int, values.sum(axis=0))
        table.append([name,N,len(set(starts)),wins,100*wins/N,acc/N,damage,100*damage/N,cost/N,shots/N])
    paired = [["metric","graph_only","dose_only","both","neither","difference"]]
    for i, label in enumerate(("complete","accuracy_pct","damaged","exposure","shots")):
        x, y = outcomes["policy"][:,i], outcomes["dose_aware"][:,i]
        delta = (x-y) * (100 if i in (0,2) else 1)
        counts = [(x>y).sum(), (x<y).sum(), (x*y).sum(), ((1-x)*(1-y)).sum()] if i in (0,2) else [""]*4
        paired.append([label,*counts,round(float(delta.mean()),6)])
    return table, paired


def two(n):
    return str(Decimal(str(n)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def examples(data):
    payload = {}
    xy = geometry()
    edges = [[i,j] for i,(x,y) in enumerate(xy) for j,(u,v) in enumerate(xy)
             if i<j and abs((x-u)**2 + (y-v)**2 - 1) < 1e-4]
    for episode in (5,4):
        for name in NAMES[:2]:
            r = data["runs"][name][episode-1]
            steps = []
            for f in r["frames"][1:]:
                for b in (f["requested_site"], f["landing"]):
                    if b is not None:
                        assert sorted((f["origin"],b)) in edges
                steps.append({"from":f["origin"], "aim":f["requested_site"], "land":f["landing"],
                              "event":f["event"], "cost":f["exposure"]})
            payload[f"{name}{episode}"] = dict(start=r["initial"],seed=str(r["episode_seed"]),steps=steps)
    shared = dict(xy=[[round(x*1.4606,5),round(y*1.4606,5)] for x,y in xy],edges=edges,target=sorted(GOAL))
    return {"cell":shared,"examples":payload}


def outputs():
    data = read()
    scores, pairs = summarize(data)
    for name, rows in zip(("c1","paired"), (scores,pairs)):
        stream = io.StringIO()
        csv.writer(stream, lineterminator="\n").writerows(rows)
        yield OUT / (name+".csv"), stream.getvalue()
    cases = examples(data)
    cases["results"] = [[name, str(row[3]), two(row[5])+"%", two(row[7])+"%", two(row[8]), two(row[9])]
                        for name,row in zip(("Graph","Dose-aware","Greedy","Random"),scores[1:])]
    yield ROOT / "web/c1.json", json.dumps(cases, indent=2) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="regenerate tables and web examples")
    args = cli.parse_args()
    for path, text in outputs():
        if args.write:
            path.write_bytes(text.encode())
        if path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"stale file: {path.name}")
        if path.suffix == ".csv":
            print(text)
