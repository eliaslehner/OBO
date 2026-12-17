"""Paired estimates conditional on three trained policies, with one row per method."""
import csv
from pathlib import Path

import numpy as np

from .evaluate import check_stage, runs, validate
from .fit import CFG, JOBS, RUN, folder, read
from .policy import ARMS

METHODS = (*ARMS, *CFG["comparators"], *CFG["baselines"])
SEEDS = CFG["train"]["seeds"]


def interval(differences):
    """Keep all training seeds for each resampled environment scenario."""
    data = np.asarray(differences, dtype=float)
    if data.ndim != 2 or not data.shape[1]:
        raise ValueError("Expected fit by scenario array")
    paired = data.mean(axis=0)
    rng = np.random.default_rng(9182)
    draws = rng.choice(paired, size=(5000, len(paired)), replace=True)
    lo, hi = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    return dict(delta_pp=100 * paired.mean(), low_pp=100 * lo, high_pp=100 * hi)


def metrics(episodes):
    records = [e["metrics"] for e in episodes]
    occupied = np.array([11 in e["initial"] for e in episodes])
    left = np.array([any(11 not in f["sites"] for f in e["frames"][1:]) for e in episodes])
    return dict(success=np.array([int(m["exact_completion"]) for m in records]),
                damage=np.array([int(m["damage_events"] > 0) for m in records]),
                accuracy=np.array([m["accuracy_pct"] for m in records]),
                actions=np.array([m["actions"] for m in records]),
                exposure=np.array([m["exposure"] for m in records]),
                occupied=occupied, vacated=occupied & left)


def describe(data):
    starts = data["occupied"]
    success = data["success"]
    return dict(trials=success.size, complete=success.sum(), completion_pct=100 * success.mean(),
                accuracy_pct=data["accuracy"].mean(), damage_pct=100 * data["damage"].mean(),
                actions=data["actions"].mean(), exposure=data["exposure"].mean(),
                occupied=starts.sum(), vacated=data["vacated"].sum(),
                occupied_complete=success[starts].sum(), empty_complete=success[~starts].sum())


def contrast(a, b):
    diff = a["success"] - b["success"]
    joint = (a["success"] == 1) & (b["success"] == 1)
    result = dict(**interval(diff), wins=(diff == 1).sum(), losses=(diff == -1).sum(),
                  joint=joint.sum(), occupied_gain=diff[a["occupied"]].sum(),
                  empty_gain=diff[~a["occupied"]].sum())
    for name in ("actions", "exposure"):
        result[f"joint_{name}_delta"] = (a[name] - b[name])[joint].mean() if joint.any() else None
    return result


def summarize(reports, target):
    reference = None
    samples = {name: [] for name in METHODS}
    per_fit, summary, comparisons = [], [], []
    for seed, report in zip(SEEDS, reports, strict=True):
        reference = validate(report, target, reference)
        if (report["training"]["target"], report["training"]["seed"]) != (target, seed):
            raise ValueError("Unexpected target or training seed")
        view = runs(report)
        for name in METHODS:
            row = metrics(view[name])
            samples[name].append(row)
            per_fit.append(dict(target=target, seed=seed, method=name, **describe(row),
                                **report["diagnostics"].get(name, {})))
    panel = {}
    for name, rows in samples.items():
        panel[name] = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        stats = {k: sum(r["diagnostics"][name][k] for r in reports)
                 for k in reports[0]["diagnostics"].get(name, {})}
        summary.append(dict(target=target, method=name, scenarios=len(reference),
                            distinct_starts=len({tuple(item[1]) for item in reference}),
                            **describe(panel[name]), **stats))
    for base in ("router", "planner_two", "fixed_two", "features", "filter"):
        for name in ARMS:
            if name != base:
                comparisons.append(dict(target=target, method=name, reference=base,
                                        **contrast(panel[name], panel[base])))
    return per_fit, summary, comparisons


def save(path, rows):
    with Path(path).open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def tables(stage):
    check_stage(stage)
    combined = [[], [], []]
    for target in CFG["targets"]:
        reports = [read(folder(target, s) / f"{stage}.json") for s in SEEDS]
        for rows, block in zip(combined, summarize(reports, target), strict=True):
            rows.extend(block)
    for name, rows in zip(("per_seed", "summary", "contrasts"), combined, strict=True):
        save(RUN / f"{stage}_{name}.csv", rows)


if __name__ == "__main__":
    save(RUN / "training.csv", [read(folder(t, s) / "training.json") for t, s in JOBS])
    tables("dev")
    if (RUN / "holdout.json").exists():
        tables("final")
