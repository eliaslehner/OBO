"""Recount all attempts and compare controllers within each Y placement."""
from math import sqrt
from statistics import NormalDist

import numpy as np

from .run import CASES, LABELS, N, declaration, records
from experiment5.design import write_csv

METRICS = ("completion_pct", "damage_pct", "exposure", "actions", "accuracy_pct")
BOOTSTRAP = 620570


def trial(row, plan):
    """Derive terminal outcomes from the trajectory and the declared target."""
    m, frames = row["metrics"], row["frames"]
    target, limits = plan.structure.target, plan.settings
    spent = 0
    for i, frame in enumerate(frames[1:], 1):
        swapped = frame["event"] in ("exchange", "unintended")
        dose = frame["step_exposure"]
        spent += dose
        if (frame["relaxation_fs"] != float(swapped)
                or frame["event"] not in ("exchange", "unintended", "miss", "damage")
                or (frame["event"] == "damage" and i != len(frames) - 1)
                or dose not in (1, 2, 3) or dose != frame["requested_exposure"]
                or frame["exposure"] != spent or frame["remaining_exposure"] != limits.exposure - spent
                or frame["remaining_actions"] != limits.actions - i):
            raise ValueError(f"Invalid frame {i} at seed {row['episode_seed']}")
    final = tuple(frames[-1]["sites"])
    complete = final == target
    damage = frames[-1]["event"] == "damage"
    accuracy = 100 * len(set(final).intersection(target)) / len(target)
    reason = m["termination"]
    if (not m["valid"] or m["invalid_actions"] or m["protected_violations"]
            or tuple(row["final"]) != final or len(set(final)) != len(final) or len(final) != len(target)
            or m["initial_distance"] != limits.displacement or m["accuracy_pct"] != accuracy
            or m["exact_completion"] != complete or complete != (reason == "complete")
            or m["damage_events"] != int(damage) or damage != (reason == "synthetic_damage")
            or not 0 < m["actions"] == len(frames) - 1 <= limits.actions
            or not 0 < m["exposure"] == spent <= limits.exposure
            or reason not in ("complete", "synthetic_damage", "exposure_budget", "action_limit")
            or (reason == "exposure_budget" and spent != limits.exposure)
            or (reason == "action_limit" and (m["actions"] != limits.actions or spent == limits.exposure))):
        raise ValueError(f"Invalid terminal metrics at seed {row['episode_seed']}")
    return (100 * complete, 100 * damage, spent, m["actions"], accuracy,
            reason == "exposure_budget", reason == "action_limit")


def paired_data(stream, case):
    plan = declaration(case)
    starts, data = {}, {}
    for seed, groups in stream:
        if seed in data:
            raise ValueError(f"Duplicate scenario {seed}")
        values = {}
        for group in groups:
            row = group["row"]
            initial, first = row["initial"], row["frames"][0]
            slots = tuple(first["sites_by_slot"])
            if (seed != row["episode_seed"] or not group["labels"]
                    or sorted(slots) != initial or first["sites"] != initial
                    or len(slots) != len(set(slots)) or len(slots) != len(plan.structure.target)
                    or starts.setdefault(seed, slots) != slots):
                raise ValueError(f"Unpaired scenario {seed}")
            observation = trial(row, plan)
            for label in group["labels"]:
                if label in values:
                    raise ValueError(f"Duplicate method {label}")
                values[label] = observation
        if set(values) != set(LABELS):
            raise ValueError(f"Incomplete panel at seed {seed}")
        data[seed] = [values[name] for name in LABELS]
    if len(data) != N:
        raise ValueError(f"Expected {N} scenarios, got {len(data)}")
    order = sorted(data)
    return np.array([sorted(starts[s]) for s in order]), np.array([data[s] for s in order])


def wilson(count, n):
    """Two-sided 95% Wilson score interval in percent."""
    z = NormalDist().inv_cdf(.975)
    center = count + z*z/2
    radius = z * sqrt(count * (1 - count/n) + z*z/4)
    return (max(0., 100 * (center - radius) / (n + z*z)),
            min(100., 100 * (center + radius) / (n + z*z)))


def describe(starts, data):
    n = len(data)
    means = dict(zip(METRICS, data[:, :len(METRICS)].mean(axis=0), strict=True))
    complete, damage = np.count_nonzero(data[:, :2], axis=0)
    cl, ch = wilson(complete, n)
    dl, dh = wilson(damage, n)
    return dict(trials=n, starts=len(np.unique(starts, axis=0)), complete=int(complete),
                damage=int(damage), budget=int(data[:, -2].sum()), action_limit=int(data[:, -1].sum()),
                **means, low_completion_pct=cl, high_completion_pct=ch,
                low_damage_pct=dl, high_damage_pct=dh,
                meets_targets=bool(100*complete >= 85*n and 100*damage < 10*n),
                intervals_clear=bool(cl >= 85 and dh < 10))


def contrasts(case, data):
    """Paired percentile intervals. Each draw keeps all methods on a seed together."""
    n = len(data)
    methods = [name for name in LABELS if name != "risk"]
    differences = np.column_stack([data[:, LABELS.index("risk"), :len(METRICS)]
                                   - data[:, LABELS.index(name), :len(METRICS)] for name in methods])
    rng = np.random.default_rng(BOOTSTRAP)
    draws = np.empty((10_000, differences.shape[1]))
    for block in np.split(draws, 40):
        counts = rng.multinomial(n, np.full(n, 1/n), size=len(block))
        block[:] = counts @ differences / n
    low, high = np.percentile(draws, (2.5, 97.5), axis=0)
    for j, method in enumerate(methods):
        row = dict(case=case, method="risk", reference=method, scenarios=n)
        for prefix, values in (("delta_", differences.mean(axis=0)), ("low_", low), ("high_", high)):
            for i, name in enumerate(METRICS):
                row[prefix + name] = values[j * len(METRICS) + i]
        yield row


def save(root, directory=None):
    tables = dict(summary=[], site11=[], contrasts=[])
    for case in CASES:
        starts, data = paired_data(records(root, case), case)
        occupied = (starts == 11).any(axis=1)
        for j, name in enumerate(LABELS):
            values = data[:, j]
            tables["summary"].append(dict(case=case, method=name, **describe(starts, values)))
            for status, mask in (("occupied", occupied), ("empty", ~occupied)):
                if mask.any():
                    tables["site11"].append(dict(case=case, method=name, initial_11=status,
                                                 **describe(starts[mask], values[mask])))
        tables["contrasts"].extend(contrasts(case, data))
    for name, rows in tables.items():
        formatted = [{k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                      for k, v in row.items()} for row in rows]
        write_csv((directory or root) / f"{name}.csv", formatted)
    return tables
