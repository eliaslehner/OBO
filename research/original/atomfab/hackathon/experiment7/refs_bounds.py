"""Feasibility of completion, damage and dose under the public discrete law.

No episode seeds are used. The reset enumeration checks that every prefix
can continue, as required for the uniform-outward probability calculation.
"""
import argparse
import csv
from hashlib import sha256

import numpy as np
from scipy.optimize import linprog

from experiment5.design import write_csv
from experiment5.develop import exact_law
from experiment6.policy import reset_mass
from .design import plans
from .references import Graph, OUTPUT, _solver, load_controllers


def forward(g, table, law, starts):
    """Propagate all surviving paths independently of the Bellman values."""
    steps, units = g.limits
    # g.edge names the intended destination state. Recover the edge index
    # because the two alternative destinations also depend on the command.
    edges = np.full_like(g.edge, -1)
    edges[g.before, g.base_command // 3] = np.arange(len(g.before))
    mass = np.zeros((units + 1, len(g.sites)))
    mass[units] = starts
    success = damage = exposure = actions = exhausted = 0.
    for t in range(steps, 0, -1):
        b, s = np.nonzero(mass)
        weight = mass[b, s]
        code = table[t, b, s]
        dose = code % 3 + 1
        if np.any(code >= 9 * len(g.target)) or np.any(dose > b):
            raise ValueError("Missing or unaffordable decision")
        e = edges[s, code // 3]
        if np.any(e < 0):
            raise ValueError("Illegal exchange")
        hit, slip, fail, miss = law[g.edge_class[e], dose - 1].T
        actions += weight.sum()
        exposure += weight @ dose
        damage += weight @ fail
        mass.fill(0.)
        for dest, prob in ((g.after[e], hit), (g.alt1[e], slip / 2),
                           (g.alt2[e], slip / 2), (s, miss)):
            np.add.at(mass, (b - dose, dest), weight * prob)
        success += mass[:, g.goal].sum()
        mass[:, g.goal] = 0.
        exhausted += mass[0].sum()
        mass[0] = 0.
    exhausted += mass.sum()
    np.testing.assert_allclose(success + damage + exhausted, 1., atol=1e-11, rtol=0.)
    return dict(completion_pct=100 * success, damage_pct=100 * damage, exposure=exposure,
                actions=actions, exhausted_pct=100 * exhausted)


def _witness(rows):
    """Prefer a deterministic witness. Otherwise randomize once per episode."""
    stats = np.array([[r[k] for r in rows] for k in ("completion_pct", "damage_pct", "exposure")])
    direct = np.flatnonzero((stats[0] >= 85.) & (stats[1] < 10.) & (stats[2] <= 10.))
    if direct.size:
        weights = np.zeros(len(rows))
        weights[direct[stats[0, direct].argmax()]] = 1.
    else:
        lp = linprog(-stats[0], stats[1:], [9.99999, 9.99999],
                     np.ones((1, len(rows))), [1.], bounds=(0, None))
        if not lp.success:
            return None
        weights = lp.x
    c, d, e = stats @ weights
    if c < 85. or d >= 10. or e > 10.:
        return None
    return dict(witness_completion_pct=c, witness_damage_pct=d, witness_exposure=e,
                witness_weights=" ".join(f"{i}={w:.17g}" for i, w in enumerate(weights) if w))


def _next_prices(rows):
    """Minimize the largest cut C_i + p(.1-D_i) + q(10-E_i).

    The LP only proposes new nonnegative prices. Certificates always use the
    global Bellman optimum for those prices, never the restricted LP value.
    """
    a = [[.1 - r["damage_pct"] / 100, 10. - r["exposure"], -1.] for r in rows]
    b = [-r["completion_pct"] / 100 for r in rows]
    lp = linprog([0., 0., 1.], a, b, bounds=[(0, 100.), (0, 2.), (None, None)])
    if not lp.success:
        raise ValueError(lp.message)
    return tuple(lp.x[:2])


def bounds(plan, *, cuda=False):
    g = Graph(plan)
    law = exact_law(g, 1.)
    starts = reset_mass(g, plan)
    solve = _solver(g, cuda)
    controls = load_controllers(plan)
    expected = [dict(method=k, **forward(g, controls[k].table, law, starts))
                for k in ("exp3", "exp6", "dp")]
    support = [dict(sites=" ".join(map(str, g.sites[j])), probability=starts[j])
               for j in np.flatnonzero(starts)]
    rows = []

    def price(p, q):
        table, values = solve(law, p, q)
        if not p and not q:
            np.testing.assert_array_equal(table, controls["dp"].table)
        metrics = forward(g, table, law, starts)
        score = starts @ values
        check = (metrics["completion_pct"] - p * metrics["damage_pct"]) / 100 - q * metrics["exposure"]
        np.testing.assert_allclose(score, check, atol=1e-11, rtol=1e-12)
        rows.append(dict(index=len(rows), damage_price=p, exposure_price=q, score=score,
                         upper_joint_pct=100 * (score + .1 * p + 10 * q),
                         **metrics, table_sha256=sha256(table).hexdigest()))

    # Include the single-constraint prices from experiments 5 and 6.
    for p, q in ((0., 0.), (1., 0.), (31.07421875, 0.), (0., .0161), (1., .01)):
        price(p, q)
    for _ in range(20):
        if min(r["upper_joint_pct"] for r in rows) < 85. or _witness(rows):
            break
        price(*_next_prices(rows))
    witness = _witness(rows)
    upper = min(rows, key=lambda r: r["upper_joint_pct"])
    if witness and witness["witness_completion_pct"] > upper["upper_joint_pct"] + 1e-8:
        raise ValueError("Feasibility witness exceeds bound")
    status = "yes" if witness else "no" if upper["upper_joint_pct"] < 85. else "unresolved"
    summary = dict(states=len(g.sites), distinct_starts=len(support),
                   max_completion_pct=rows[0]["completion_pct"],
                   upper_at_10_damage_pct=min(r["upper_joint_pct"] for r in rows if not r["exposure_price"]),
                   upper_at_10_exposure_pct=min(r["upper_joint_pct"] for r in rows if not r["damage_price"]),
                   upper_joint_pct=upper["upper_joint_pct"], bound_index=upper["index"],
                   joint_feasible=status, witness_completion_pct="", witness_damage_pct="",
                   witness_exposure="", witness_weights="")
    if witness:
        summary.update(witness)
    return summary, rows, support, expected


def save(cuda):
    files = {k: [] for k in ("feasibility", "certificates", "starts", "model_expectations")}
    for case, plan in plans().items():
        summary, rows, support, expected = bounds(plan, cuda=cuda)
        for target, data in zip(files.values(), ([summary], rows, support, expected), strict=True):
            target.extend(dict(case=case, **row) for row in data)
        print(case, summary["joint_feasible"], summary["upper_joint_pct"], flush=True)
    for key, data in files.items():
        path = OUTPUT / f"{key}.csv"
        if path.exists():
            with path.open(encoding="utf-8", newline="") as stream:
                for old, new in zip(csv.DictReader(stream), data, strict=True):
                    if old.keys() != new.keys():
                        raise ValueError(f"{path} columns differ")
                    for field, value in new.items():
                        if isinstance(value, (float, np.floating)):
                            np.testing.assert_allclose(float(old[field]), value, atol=1e-10, rtol=1e-12)
                        elif old[field] != str(value):
                            raise ValueError(f"{path} changed {field}")
        else:
            write_csv(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    save(parser.parse_args().cuda)
