"""Paired Y-risk estimates conditional on the fitted models and the five test rates."""
from collections import namedtuple
import csv
from pathlib import Path

import numpy as np

from .calibrate import PROBES
from .design import FACTORS, FITS, N

CALIBRATED = ("learned", "uncosted")
GROUPS = {
    **{m: [f"{m}-{i}" for i in range(1, FITS + 1)] for m in CALIBRATED},
    **{m: [m] for m in ("nominal", "midpoint", "oracle", "public", "oracle_free",
                        "planner_two", "planner")},
}
LABELS = [label for group in GROUPS.values() for label in group]
CONTRASTS = [("learned", m) for m in GROUPS if m != "learned"] + [
    ("uncosted", "public"), ("uncosted", "oracle_free")]
TARGET = (3, 11, 12, 13)
Trial = namedtuple("Trial", "complete damage budget action_limit accuracy exposure actions "
                            "utility indirect_complete")


def _trial(row, penalty):
    """Recount successes from the final frame. Retain the cost of every failure."""
    m, frames = row["metrics"], row["frames"]
    final = tuple(frames[-1]["sites"])
    complete = final == TARGET
    damage = m["damage_events"] > 0
    reason = m["termination"]
    accuracy = 25 * len(set(final).intersection(TARGET))
    if (not m["valid"] or m["invalid_actions"] or m["protected_violations"]
            or tuple(row["final"]) != final or len(final) != 4 or len(set(final)) != 4
            or complete != m["exact_completion"] or complete != (reason == "complete")
            or damage != (reason == "synthetic_damage") or m["accuracy_pct"] != accuracy
            or reason not in ("complete", "synthetic_damage", "exposure_budget", "action_limit")
            or not 0 < m["actions"] == len(frames) - 1 <= 18
            or not 0 < m["exposure"] == frames[-1]["exposure"] <= 32):
        raise ValueError(f"Invalid trial metrics at seed {row['episode_seed']}")

    indirect = False
    if complete and 11 not in row["initial"]:
        # An atom can leave 11 and return. Credit the last entry only.
        entries = [b["event"] for a, b in zip(frames, frames[1:])
                   if 11 not in a["sites"] and 11 in b["sites"]]
        indirect = entries[-1] == "unintended"
    return Trial(complete, damage, reason == "exposure_budget", reason == "action_limit",
                 accuracy, m["exposure"], m["actions"], complete - penalty * m["exposure"],
                 indirect)


def _paired(records, penalty):
    """Stream trajectories into a compact factor × controller × seed × metric array."""
    starts = {}
    rows = {f: {} for f in FACTORS}
    for record in records:
        factor, runs = record["factor"], record["runs"]
        if factor not in rows or runs.keys() != set(LABELS):
            raise ValueError("Unexpected factor or controller set")
        seed = runs["planner_two"]["episode_seed"]
        if seed in rows[factor]:
            raise ValueError(f"Duplicate scenario at factor {factor}, seed {seed}")
        values = []
        for name in LABELS:
            row = runs[name]
            first = row["frames"][0]
            initial, slots = tuple(row["initial"]), tuple(first["sites_by_slot"])
            if (row["episode_seed"] != seed or tuple(first["sites"]) != initial
                    or tuple(sorted(slots)) != initial or len(initial) != 4 or len(set(initial)) != 4
                    or starts.setdefault(seed, slots) != slots):
                raise ValueError(f"Unpaired scenario at factor {factor}, seed {seed}, {name}")
            values.append(_trial(row, penalty))
        rows[factor][seed] = values
    if not starts or any(panel.keys() != starts.keys() for panel in rows.values()):
        raise ValueError("All five rates must share the same nonempty scenario set")
    seeds = sorted(starts)
    cube = np.array([[panel[s] for s in seeds] for panel in rows.values()], dtype=float)
    return np.array([sorted(starts[s]) for s in seeds]), cube.transpose(0, 2, 1, 3)


def _describe(starts, data):
    trial = Trial(*np.moveaxis(data, -1, 0))
    return dict(fits=data.shape[1], scenarios=len(starts), starts=len(np.unique(starts, axis=0)),
                trials=trial.complete.size, completion_pct=100 * trial.complete.mean(),
                accuracy_pct=trial.accuracy.mean(), damage_pct=100 * trial.damage.mean(),
                exposure=trial.exposure.mean(), actions=trial.actions.mean(),
                utility=trial.utility.mean(), complete=int(trial.complete.sum()),
                damage=int(trial.damage.sum()), budget=int(trial.budget.sum()),
                action_limit=int(trial.action_limit.sum()),
                indirect_complete=int(trial.indirect_complete.sum()))


def _intervals(values):
    """Resample whole seeds, so fits, methods and rates always move together."""
    n, width = values.shape
    rng = np.random.default_rng(49182)
    draws = np.empty((10_000, width))
    for chunk in np.split(draws, 20):
        counts = rng.multinomial(n, np.full(n, 1 / n), size=len(chunk))
        chunk[:] = (counts / n) @ values
    return np.percentile(draws, (2.5, 97.5), axis=0).T


def summarize(records, penalty):
    """Report each factor and their equal-weight mean. Utility is in probability units."""
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Expected a finite nonnegative exposure penalty")
    starts, cube = _paired(records, penalty)
    occupied = (starts == 11).any(axis=1)
    tables = dict(summary=[], contrasts=[], per_fit=[], site11=[])
    for i, factor in enumerate((*FACTORS, "all")):
        panel = cube if factor == "all" else cube[i:i+1]
        averages, estimates, destinations = {}, [], []
        for method, labels in GROUPS.items():
            data = panel[:, [LABELS.index(k) for k in labels]]
            # First average fits within scenario and rate, then average rates.
            averages[method] = Trial(*data.mean(axis=1).mean(axis=0).T)
            row = dict(factor=factor, method=method, **_describe(starts, data))
            tables["summary"].append(row)
            estimates.append(averages[method].exposure)
            destinations.append((row, "exposure"))
            for j, agent in enumerate(labels):
                tables["per_fit"].append(dict(factor=factor, method=method, agent=agent,
                                              **_describe(starts, data[:, j:j+1])))
            for status, mask in (("occupied", occupied), ("empty", ~occupied)):
                if mask.any():
                    tables["site11"].append(dict(factor=factor, method=method, initial_11=status,
                                                 **_describe(starts[mask], data[:, :, mask])))

        for method, ref in CONTRASTS:
            a, b = averages[method], averages[ref]
            row = dict(factor=factor, method=method, reference=ref, scenarios=len(starts))
            for suffix, diff in (("pp", 100 * (a.complete - b.complete)),
                                 ("damage_pp", 100 * (a.damage - b.damage)),
                                 ("exposure", a.exposure - b.exposure),
                                 ("actions", a.actions - b.actions),
                                 ("utility", a.utility - b.utility)):
                row[f"delta_{suffix}"] = diff.mean()
                estimates.append(diff)
                destinations.append((row, suffix))
            tables["contrasts"].append(row)
        bounds = _intervals(np.column_stack(estimates))
        for (row, suffix), (low, high) in zip(destinations, bounds, strict=True):
            row[f"low_{suffix}"], row[f"high_{suffix}"] = low, high
    # One model per 800-build batch. This is a fixed offset at every bootstrap draw.
    for row in tables["summary"]:
        overhead = PROBES / N if row["method"] in CALIBRATED else 0.
        for prefix in ("", "low_", "high_"):
            row[prefix + "amortized_exposure"] = row[prefix + "exposure"] + overhead
    return tables


def save(records, directory, penalty):
    tables = summarize(records, penalty)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (directory / f"{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: round(v, 8) if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
    return tables
