"""Integrate over the exact Y-risk reset distribution. No holdout scenarios."""
import argparse
from collections import defaultdict

import numpy as np

from atomfab_gym.environments.lattice import matching_distance
from .design import (CAP, FACTORS, GRID, LOCK, PRICE, RUN, SchedulerLock, calibrations,
                     now, write_csv, write_json_atomic)
from .solver import Cuda, compare, cpu, graph, shifted, switched
from experiment4.environment import laws, make_env


def start_mass(g):
    """The first valid entry of a shuffled move list is uniform over valid moves."""
    with make_env(1) as env:
        lattice, design = env.lattice, env.design
        editable = [int(x) for x in lattice.ids if x not in design.protected]
        costs = lattice.target_distances(editable, design.target)
        frontier = {g.goal: 1.}
        for depth in range(1, env.settings.displacement + 1):
            following = defaultdict(float)
            for i, mass in frontier.items():
                end = g.first[i + 1] if i + 1 < len(g.first) else len(g.after)
                candidates = [j for j in g.after[g.first[i]:end]
                              if matching_distance(costs, g.sites[j]) == depth]
                if not candidates:
                    raise ValueError("Backtracking would invalidate uniform outward probabilities")
                for j in candidates:
                    following[j] += mass / len(candidates)
            frontier = following
    p = np.zeros(len(g.sites))
    for k, w in frontier.items():
        p[k] = w
    if not np.isclose(p.sum(), 1):
        raise ValueError("Missing reset probability")
    return p


def forward(g, table, law, p0):
    """Expected production metrics, including damage and exhaustion paths."""
    steps, units = g.limits
    edge = np.full((len(g.sites), 12), -1, dtype=np.int32)
    edge[g.before, g.base_command // 3] = np.arange(len(g.before))
    mass = np.zeros((units + 1, len(g.sites)))
    mass[units] = p0
    success = damage = exposure = exhausted = 0.
    for t in range(steps, 0, -1):
        b, s = np.nonzero(mass)
        p = mass[b, s]
        code = table[t, b, s]
        dose = code % 3 + 1
        if np.any(code >= 36) or np.any(dose > b):
            raise ValueError("Missing or unaffordable action")
        e = edge[s, code // 3]
        if np.any(e < 0):
            raise ValueError("Illegal edge")
        hit, slip, fail, miss = law[g.edge_class[e], dose - 1].T
        exposure += p @ dose
        damage += p @ fail
        mass.fill(0.)
        for dest, prob in ((g.after[e], hit), (g.alt1[e], slip / 2),
                           (g.alt2[e], slip / 2), (s, miss)):
            np.add.at(mass, (b - dose, dest), p * prob)
        success += mass[:, g.goal].sum()
        mass[:, g.goal] = 0.
        exhausted += mass[0].sum()
        mass[0] = 0.
    if abs(success + damage + exhausted + mass.sum() - 1.) > 1e-10:
        raise ValueError("Lost probability in the forward pass")
    return dict(completion_pct=100 * success, exposure=exposure, damage_pct=100 * damage)


def select(rows):
    eligible = [r for r in rows if r["exposure"] <= CAP]
    if eligible:
        return max(eligible, key=lambda r: (r["completion_pct"], -r["exposure"], r["price"]))
    return min(rows, key=lambda r: (r["exposure"], -r["completion_pct"], -r["price"]))


def search(g, solve, estimate, starts):
    law = shifted(g.prior, estimate)
    occupied, values = solve(g, law, PRICE)
    curve = []
    for price in GRID:
        empty = occupied if price == PRICE else solve(g, law, price)[0]
        metrics = forward(g, switched(g, empty, occupied), law, starts)
        if price == PRICE:
            score = metrics["completion_pct"] / 100 - price * metrics["exposure"]
            if abs(score - starts @ values) > 1e-10:
                raise ValueError("Forward score and Bellman prediction disagree")
        curve.append(dict(price=price, **metrics))
    return curve


def exact_law(g, factor):
    # Work in the graph's class order, using simulator probabilities before
    # their conversion to the public float32 observations.
    event = laws(factor)
    profiles = [np.array([row[k] for k in ("exchange", "unintended", "damage", "miss")]).T
                for row in event.values()]
    profiles.sort(key=lambda row: row[0, 0])
    result = np.stack(profiles)
    np.testing.assert_allclose(result, shifted(g.prior, factor), rtol=0, atol=1e-7)
    return result


def bounds(g, solve, starts):
    rows = []
    for factor in FACTORS:
        law = exact_law(g, factor)
        for price in (*GRID, *(i / 10_000 for i in range(185, 301, 5))):
            _, values = solve(g, law, price)
            v = float(starts @ values)
            rows.append(dict(factor=factor, price=price, score=v,
                             upper_10_pct=100 * (v + price * 10),
                             upper_968_pct=100 * (v + price * 9.68),
                             min_build_for_80=(.80 - v) / price if price else ""))
    return rows


def develop(cuda):
    if (RUN / "freeze.json").exists():
        raise ValueError("Development closed")
    g = graph()
    solve = Cuda(g) if cuda else cpu
    if cuda:
        bench = compare(g, solve)
        print(bench, flush=True)
        write_json_atomic(RUN / "benchmark.json", bench)
    mass = start_mass(g)
    write_csv(RUN / "starts.csv", [dict(sites=" ".join(map(str, g.sites[i])), probability=mass[i])
                                   for i in np.flatnonzero(mass)])
    rows, choices = [], []
    for model in calibrations():
        # Factor and fit identify an archived batch only. Never pass them to search.
        curve = search(g, solve, model["estimate"], mass)
        best = select(curve)
        key = {k: model[k] for k in ("factor", "fit", "estimate")}
        choices.append(dict(**key, **best, feasible=bool(best["exposure"] <= CAP)))
        rows.extend(dict(**key, **r) for r in curve)
        print(now(), key, best, flush=True)
    write_csv(RUN / "development.csv", rows)
    write_csv(RUN / "bounds.csv", bounds(g, solve, mass))
    write_json_atomic(RUN / "prices.json", choices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    with SchedulerLock(LOCK, purpose="experiment5-development"):
        develop(parser.parse_args().cuda)
