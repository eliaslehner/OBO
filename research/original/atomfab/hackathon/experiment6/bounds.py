"""Integrate over all starts and certify limits separately from the hybrid panel."""
import argparse
from pathlib import Path

import numpy as np

from .policy import CASES, controllers, declaration, graph, reset_mass
from .run import RUN
from experiment5.design import write_csv
from experiment5.develop import exact_law, forward

# The fine point came from a pre-test bisection around the 10% damage crossing.
PENALTIES = (0., .5, 1., 2., 4., 8., 16., 24., 31.07421875, 35., 50., 128., 100000.)


def optimistic_score(g, law, starts, penalty=4.5, steps=100):
    """Allow cost-free stopping, unlimited dose and free success after 'steps'."""
    model = g.priced(penalty)
    weights = [model.probabilities(law, d) for d in (1, 2, 3)]
    value = np.ones(len(g.sites))
    for _ in range(steps):
        edges = np.maximum.reduce([model.backups(value, w) for w in weights])
        value = np.maximum(0., np.maximum.reduceat(edges, g.first))
        value[g.goal] = 1.
    return float(starts @ value)


def certificate(g, law, starts, penalty):
    model = g.priced(penalty)
    table, values = model.solve(law)
    metrics = forward(g, table, law, starts)
    score = float(starts @ values)
    check = (metrics["completion_pct"] - penalty * metrics["damage_pct"]) / 100
    np.testing.assert_allclose(score, check, rtol=1e-12, atol=1e-12)
    return dict(penalty=penalty, score=score, **metrics,
                upper_at_10_pct=100 * (score + penalty * .1),
                lower_damage_pct=max(0., -100 * score / penalty) if penalty else 0.)


def save(directory):
    directory.mkdir(parents=True, exist_ok=True)
    bounds, predicted, resets = [], [], []
    for case in CASES:
        g = graph(case)
        starts = reset_mass(g, declaration(case))
        law = exact_law(g, 1.)
        resets.extend(dict(case=case, sites=" ".join(map(str, g.sites[j])), probability=starts[j])
                      for j in np.flatnonzero(starts))
        for label, controller in controllers(g).items():
            if label == "planner_two":
                continue
            predicted.append(dict(case=case, method=label,
                                  **forward(g, controller.table, law, starts)))
        for p in PENALTIES:
            row = certificate(g, law, starts, p)
            bounds.append(dict(case=case, **row))
            print(case, p, row["completion_pct"], row["damage_pct"], flush=True)
        if case == "original":
            score = optimistic_score(g, law, starts)
            write_csv(directory / "relaxed.csv", [dict(case=case, penalty=4.5, steps=100,
                      score=score, upper_at_10_pct=100 * (score + .45))])
    write_csv(directory / "bounds.csv", bounds)
    write_csv(directory / "model_expectations.csv", predicted)
    write_csv(directory / "starts.csv", resets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUN)
    save(parser.parse_args().root)
