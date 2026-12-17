"""Recount all paths and resample independent scenarios as intact blocks."""
import numpy as np

from .design import BOOTSTRAP, CALIBRATED, FACTORS, GROUPS, LABELS, N, PROBES, write_csv
from experiment4.analysis import Trial, _trial

METRICS = ("completion_pct", "damage_pct", "exposure", "amortized_exposure", "actions", "accuracy_pct")


def paired_data(records):
    starts = {}
    panels = {f: {} for f in FACTORS}
    for factor, seed, groups in records:
        if seed in panels[factor]:
            raise ValueError("Duplicate scenario")
        values = {}
        for group in groups:
            row = group["row"]
            slots = tuple(row["frames"][0]["sites_by_slot"])
            if (seed != row["episode_seed"] or starts.setdefault(seed, slots) != slots
                    or sorted(slots) != row["initial"] or row["frames"][0]["sites"] != row["initial"]):
                raise ValueError("Unpaired starting slots")
            for frame in row["frames"][1:]:
                swapped = frame["event"] in ("exchange", "unintended")
                if frame["relaxation_fs"] != float(swapped):
                    raise ValueError("Missing or unexpected hybrid validation")
            trial = _trial(row, 0.)
            for label in group["labels"]:
                if label in values:
                    raise ValueError("Repeated policy")
                values[label] = trial
        if set(values) != set(LABELS):
            raise ValueError("Missing or extra policy")
        panels[factor][seed] = [values[name] for name in LABELS]
    if not starts or any(panel.keys() != starts.keys() for panel in panels.values()):
        raise ValueError("Mismatched panels")
    order = sorted(starts)
    cube = np.array([[panel[s] for s in order] for panel in panels.values()], dtype=float)
    return np.array([starts[s] for s in order]), cube.transpose(0, 2, 1, 3)


def scenario_metrics(data, name):
    """First average fits, then settings. Probe cost is per 800-build batch."""
    a = Trial(*data.mean(axis=1).mean(axis=0).T)
    cost = PROBES / N if name in CALIBRATED else 0.
    return np.column_stack((100*a.complete, 100*a.damage, a.exposure,
                            a.exposure + cost, a.actions, a.accuracy))


def describe(data, starts, name):
    x = Trial(*np.moveaxis(data, -1, 0))
    return dict(method=name, fits=data.shape[1], scenarios=len(starts),
                starts=len(np.unique(np.sort(starts, axis=1), axis=0)), trials=x.complete.size,
                complete=int(x.complete.sum()), damage=int(x.damage.sum()),
                budget=int(x.budget.sum()), action_limit=int(x.action_limit.sum()),
                indirect_complete=int(x.indirect_complete.sum()),
                **dict(zip(METRICS, scenario_metrics(data, name).mean(axis=0), strict=True)))


def intervals(values):
    rng = np.random.default_rng(BOOTSTRAP)
    n = len(values)
    draws = np.empty((10_000, values.shape[1]))
    for block in np.split(draws, 20):
        counts = rng.multinomial(n, np.full(n, 1/n), size=len(block))
        block[:] = (counts/n) @ values
    return np.percentile(draws, (2.5, 97.5), axis=0).T


def summarize(records):
    starts, cube = paired_data(records)
    occupied = (starts == 11).any(axis=1)
    results = dict(summary=[], contrasts=[], site11=[], per_fit=[])
    for i, f in enumerate((*FACTORS, "all")):
        panel = cube if f == "all" else cube[i:i+1]
        estimates, outputs, values = {}, [], []
        for method, labels in GROUPS.items():
            data = panel[:, [LABELS.index(k) for k in labels]]
            estimates[method] = scenario_metrics(data, method)
            row = dict(factor=f, **describe(data, starts, method))
            results["summary"].append(row)
            outputs.append(row)
            values.append(estimates[method])
            for status, mask in (("occupied", occupied), ("empty", ~occupied)):
                if mask.any():
                    results["site11"].append(dict(factor=f, initial_11=status,
                                                  **describe(data[:, :, mask], starts[mask], method)))
            for j, agent in enumerate(labels):
                results["per_fit"].append(dict(factor=f, agent=agent,
                                               **describe(data[:, j:j+1], starts, method)))
        for ref, reference in estimates.items():
            if ref == "adaptive":
                continue
            diff = estimates["adaptive"] - reference
            row = dict(factor=f, method="adaptive", reference=ref, scenarios=len(starts))
            for k, point in zip(METRICS, diff.mean(axis=0), strict=True):
                row["delta_" + k] = point
            results["contrasts"].append(row)
            outputs.append(row)
            values.append(diff)
        bounds = intervals(np.column_stack(values)).reshape(len(outputs), len(METRICS), 2)
        for row, limits in zip(outputs, bounds, strict=True):
            for k, (low, high) in zip(METRICS, limits, strict=True):
                row["low_" + k] = low
                row["high_" + k] = high
    return results


def save(records, directory):
    tables = summarize(records)
    for name, rows in tables.items():
        formatted = [{k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                      for k, v in row.items()} for row in rows]
        write_csv(directory / f"{name}.csv", formatted)
    return tables
