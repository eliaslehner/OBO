"""Exploratory comparison to the bound after the primary panel opened."""
import argparse
from pathlib import Path

import numpy as np

from .analysis import METRICS, intervals, paired_data, scenario_metrics
from .design import CALIBRATED, FACTORS, GROUPS, LABELS, N, OUTPUT, PROBES, read, write_csv
from .develop import exact_law, forward, start_mass
from .run import check, draws, records
from .solver import graph
from .tables import controllers


def integrate(root):
    """Only the scorer knows the true law. Do not select or refit policies here."""
    check(root)
    g = graph()
    p = start_mass(g)
    hashes = read(root / "tables.json")["tables"]
    rows = []
    for factor in FACTORS:
        law = exact_law(g, factor)
        panel = controllers(factor, hashes)
        for method in (*CALIBRATED, "exp3"):
            scores = [forward(g, panel[label].table, law, p) for label in GROUPS[method]]
            mean = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
            probes = PROBES / N if method in CALIBRATED else 0.
            rows.append(dict(factor=factor, method=method, **mean,
                             amortized_exposure=mean["exposure"] + probes))
    return rows


def completion_only(root):
    """Unplanned contrast of two prespecified completion-only comparators."""
    starts, cube = paired_data(records(root, draws(root)))
    rows = []
    for i, factor in enumerate((*FACTORS, "all")):
        panel = cube if factor == "all" else cube[i:i+1]
        scores = {name: scenario_metrics(panel[:, [LABELS.index(k) for k in GROUPS[name]]], name)
                  for name in ("free", "exp3")}
        diff = scores["free"] - scores["exp3"]
        row = dict(factor=factor, method="free", reference="exp3", scenarios=len(starts))
        for key, value, (low, high) in zip(METRICS, diff.mean(axis=0), intervals(diff), strict=True):
            row["delta_" + key] = round(float(value), 8)
            row["low_" + key] = round(float(low), 8)
            row["high_" + key] = round(float(high), 8)
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    root = parser.parse_args().root
    write_csv(root / "model_expectations.csv", integrate(root))
    write_csv(root / "exploratory_completion.csv", completion_only(root))
