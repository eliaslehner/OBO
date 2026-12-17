"""Recount the balanced held-out panels and bootstrap paired seed clusters."""
import gzip
import json
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd

from . import OUT, SCENARIOS, SEEDS, TASKS, VOLTS


METHODS = ("ctmc_planner", "phys_rl", "dose_aware", "greedy_1s", "greedy_5s",
           "greedy", "random", "oracle_ctmc")
FITS = {m: tuple(SEEDS) if m == "phys_rl" else (0,) for m in METHODS}
CELL = ["task", "variant", "scenario"]
METRICS = ["completion_pct", "damage_pct", "dwell_s", "electrons"]
KEY = ["panel", *CELL, "kev", "budget", "index", "seed", "method", "fit"]


def wilson(successes, n):
    """Two-sided 95% Wilson score interval for a single Bernoulli proportion."""
    z = 1.959963984540054
    p = successes / n
    center = (p + z*z / (2*n)) / (1 + z*z/n)
    half = z*np.sqrt((p*(1-p) + z*z/(4*n))/n) / (1 + z*z/n)
    return max(0., center-half), min(1., center+half)


def paired_difference(candidate, reference, draws=10_000, seed=8307):
    """Candidate minus reference, shaped (cells, paired seeds, fixed fits, metrics).

    Draw scenarios within each fixed cell. Keep a seed's entire set of fits
    together by averaging over fits *before* resampling. Equal cell weights.
    """
    a, b = np.asarray(candidate, float), np.asarray(reference, float)
    if (a.ndim != 4 or b.ndim != 4 or a.shape[:2] != b.shape[:2]
            or a.shape[3] != b.shape[3] or not min(*a.shape, *b.shape, draws)):
        raise ValueError("Expected matched, nonempty [cell, seed, fit, metric] arrays")
    delta = a.mean(axis=2) - b.mean(axis=2)
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite endpoint")
    cells, n, k = delta.shape
    rng = np.random.default_rng(seed)
    estimates = np.zeros((draws, k))
    for cell in delta:
        # Turn paired bootstrap indices into counts to avoid a 4-D temporary.
        index = rng.integers(n, size=(draws, n)) + n*np.arange(draws)[:, None]
        counts = np.bincount(index.ravel(), minlength=draws*n).reshape(draws, n)
        estimates += counts @ cell
    low, high = np.percentile(estimates / (n*cells), [2.5, 97.5], axis=0)
    return delta.mean(axis=(0, 1)), low, high


def read_trials(folder=OUT):
    """Require every prespecified method/fit and matched draw in both panels."""
    rows = pd.read_csv(folder / "trials.csv.gz", dtype={"seed": str})
    if (rows[KEY].isna().any().any() or rows.duplicated(KEY).any()
            or not rows[["complete", "damage"]].isin([0, 1]).all().all()
            or (rows["complete"].astype(int) + rows.damage.astype(int) > 1).any()
            or not np.isfinite(rows[["dwell_s", "electrons", "steps"]]).all().all()
            or (rows[["dwell_s", "electrons", "steps"]] < 0).any().any()):
        raise ValueError("Invalid trial keys or metrics")
    expected = {("primary", t, v, s, 60, "fixed"): FITS
                for t, v, s in product(TASKS, range(2), SCENARIOS)}
    for t, v, k, b in product(TASKS[1:], range(2), VOLTS, ("fixed", "scaled")):
        expected["voltage", t, v, "conservative", k, b] = {"ctmc_planner": (0,)}
    groups = rows.groupby(KEY[:6])
    if set(groups.groups) != set(expected):
        raise ValueError("Missing or unexpected evaluation cells")
    voltage_seeds = {}
    for key, block in groups:
        pairs = {(m, f) for m, fits in expected[key].items() for f in fits}
        matrix = block.pivot(index="index", columns=["method", "fit"], values="seed")
        if (set(matrix.columns) != pairs or not np.array_equal(matrix.index, np.arange(100))
                or matrix.isna().any().any() or matrix.nunique(axis=1).ne(1).any()
                or matrix.iloc[:, 0].nunique() != 100):
            raise ValueError(f"Incomplete or unpaired cell {key}")
        if key[0] == "voltage":
            seeds = list(matrix.iloc[:, 0])
            if voltage_seeds.setdefault(key[1:3], seeds) != seeds:
                raise ValueError("Beam energies and budgets must share scenario seeds")
    rows["completion_pct"] = 100. * rows.complete
    rows["damage_pct"] = 100. * rows.damage
    return rows


def _statistics(block, fit):
    out = dict(fit=fit, scenarios=block.seed.nunique(), trials=len(block),
               **block[METRICS + ["steps"]].mean().to_dict())
    # Wilson applies to one binary outcome per seed, never to five dependent fits.
    if fit != -1:
        for field in METRICS[:2]:
            lo, hi = wilson(round(block[field].sum()/100), len(block))
            out["wilson_low_" + field] = 100*lo
            out["wilson_high_" + field] = 100*hi
    return out


def _array(block):
    nfit = block.fit.nunique()
    ordered = block.sort_values(CELL + ["index", "fit"])
    return ordered[METRICS].to_numpy().reshape(-1, 100, nfit, len(METRICS))


def _contrast(block, reference):
    mean, lo, hi = paired_difference(_array(block), _array(reference))
    out = {}
    for name, point, low, high in zip(("completion_pp", "damage_pp", "dwell_s", "electrons"),
                                     mean, lo, hi, strict=True):
        out["delta_" + name] = point
        out["low_" + name] = low
        out["high_" + name] = high
    return out


def summarize(rows):
    """One summary per cell, scenario and overall. Fit -1 denotes the five-fit mean."""
    primary = rows.loc[rows.panel == "primary"]
    groups = [(("all", -1, "all"), primary)]
    groups.extend((("all", -1, s), group) for s, group in primary.groupby("scenario"))
    groups.extend(primary.groupby(CELL))
    summary, contrasts = [], []
    for group, block in groups:
        scope = dict(zip(CELL, group, strict=True))
        for method, data in block.groupby("method"):
            for fit, sample in data.groupby("fit"):
                summary.append(dict(**scope, method=method, **_statistics(sample, fit)))
            if method == "phys_rl":
                summary.append(dict(**scope, method=method, **_statistics(data, -1)))
            if method in ("ctmc_planner", "phys_rl"):
                contrasts.append(dict(**scope, method=method, reference="dose_aware",
                                      scenarios=data.seed.nunique(),
                                      **_contrast(data, block[block.method == "dose_aware"])))
    return pd.DataFrame(summary), pd.DataFrame(contrasts)


def voltage_panel(rows):
    """Within each budget, subtract 60 keV using the same seeds at all energies."""
    panel = rows[rows.panel == "voltage"]
    voltage = []
    for budget, data in panel.groupby("budget"):
        for task, group in [("all", data), *data.groupby("task")]:
            ref = group[group.kev == 60]
            for kev, block in group.groupby("kev"):
                voltage.append(dict(task=task, budget=budget, kev=kev, reference_kev=60,
                                    **_statistics(block, 0), **_contrast(block, ref)))
    return pd.DataFrame(voltage)


def trajectories(folder=OUT):
    for path in sorted((folder / "trajectories").glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def behavior(rows, folder=OUT):
    """Command-weighted diagnostics at the pre-action matching distance."""
    expected = set(rows[KEY].itertuples(index=False, name=None))
    totals = defaultdict(lambda: np.zeros(7))
    for record in trajectories(folder):
        trial, steps = record["trial"], record["steps"]
        key = tuple(str(trial[k]) if k == "seed" else trial[k] for k in KEY)
        if key not in expected or len(steps) != trial["steps"]:
            raise ValueError(f"Unknown, repeated or truncated trajectory {key}")
        expected.remove(key)
        if trial["panel"] != "primary":
            continue
        for step in steps:
            group = trial["method"], trial["scenario"], step["distance"], step["requested_s"]
            values = totals[group]
            values += (1, step["dwell_s"], step["backjump"], step["backjump"] > 0,
                       len(step["events"]) > 1, step["vacancy"] is not None, step["electrons"])
    if expected:
        raise ValueError(f"Missing {len(expected)} trajectories")
    records = []
    for (method, scenario, distance, requested), counts in sorted(totals.items()):
        n, dwell, back, any_back, multi, ko, electrons = counts
        records.append(dict(method=method, scenario=scenario, distance=distance,
                            requested_s=requested, commands=int(n), mean_delivered_s=dwell/n,
                            backjumps=int(back), backjump_command_pct=100*any_back/n,
                            multiple_event_pct=100*multi/n, knock_on_pct=100*ko/n,
                            mean_electrons=electrons/n))
    return pd.DataFrame(records)


def analyze(folder=OUT):
    rows = read_trials(folder)
    summary, contrasts = summarize(rows)
    for name, data in (("summary", summary), ("contrasts", contrasts),
                       ("voltage", voltage_panel(rows)), ("behavior", behavior(rows, folder))):
        data.to_csv(folder / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n")
    print(summary.query("task == 'all' and scenario == 'all' and fit <= 0").to_string(index=False))


if __name__ == "__main__":
    analyze()
