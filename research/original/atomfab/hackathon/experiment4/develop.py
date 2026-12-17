"""Choose the common price by propagating probability mass over development starts."""
import csv

import numpy as np

from experiment3.design import parallel
from y_lab.contract import write_json_atomic
from y_lab.run import SchedulerLock
from .design import DEV_N, DEV_SEED, FACTORS, LOCK, PRICES, RUN, read, seeds
from .environment import make_env
from .policy import Policy, PricedGraph


def expected(policy, starts):
    """Follow a fixed policy forward. Check the result against its Bellman values."""
    g = policy.graph
    actions, units = g.limits
    edge = np.full((len(g.sites), 12), -1, dtype=np.int32)
    edge[g.before, g.base_command // 3] = np.arange(len(g.before))
    mass = np.zeros((units + 1, len(g.sites)))
    np.add.at(mass[units], starts, 1 / len(starts))
    exposure = completed = damage = 0.
    for t in range(actions, 0, -1):
        mass[0] = 0.
        b, state = np.nonzero(mass)
        p = mass[b, state]
        cmd = policy.table[t, b, state]
        i = edge[state, cmd // 3]
        dose = cmd % 3 + 1
        if np.any(i < 0) or np.any(dose > b):
            raise ValueError("Missing or unaffordable decision")
        hit, slip, fail, miss = policy.law[g.edge_class[i], dose - 1].T
        exposure += p @ dose
        damage += p @ fail
        mass.fill(0.)
        for dest, prob in ((g.after[i], hit), (g.alt1[i], slip / 2),
                           (g.alt2[i], slip / 2), (state, miss)):
            np.add.at(mass, (b - dose, dest), p * prob)
        completed += mass[:, g.goal].sum()
        mass[:, g.goal] = 0.
    if not np.isclose(completed - g.price * exposure, policy.initial_values[starts].mean(),
                      rtol=0., atol=1e-10):
        raise ValueError("Forward expectation disagrees with backward induction")
    return dict(completion_pct=100 * completed, exposure=exposure, damage_pct=100 * damage)


def curve(factor):
    # Starts require no physics. This phase is a model calculation only.
    with make_env(1) as env:
        obs = env.reset(seed=DEV_SEED)[0]
        g = PricedGraph(obs)
        starts = [g.index[tuple(np.flatnonzero(env.reset(seed=s)[0]["si_at_site"]))]
                  for s in seeds(DEV_SEED, DEV_N)]
    rows = []
    for price in PRICES:
        metrics = expected(Policy(g, factor, price), starts)
        rows.append(dict(factor=factor, price=price, **metrics))
        print(factor, price, round(metrics["exposure"], 3), flush=True)
    write_json_atomic(RUN / f"curve-{factor}.json", rows)
    return len(rows)


def select(rows):
    by_price = {}
    for price in PRICES:
        costs = [r["exposure"] for r in rows if r["price"] == price]
        if len(costs) != 3:
            raise ValueError("Incomplete price sweep")
        by_price[price] = float(np.mean(costs))
        if by_price[price] <= 9.40 and max(costs) <= 9.65:
            return dict(price=price, feasible=True)
    return dict(price=min(by_price, key=by_price.get), feasible=False)


def develop():
    if (RUN / "freeze.json").exists():
        raise ValueError("Development closed")
    factors = FACTORS[::2]
    parallel(curve, [(f,) for f in factors])
    rows = [r for f in factors for r in read(RUN / f"curve-{f}.json")]
    with (RUN / "development.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    choice = select(rows)
    print(choice)
    write_json_atomic(RUN / "price.json", choice)


if __name__ == "__main__":
    with SchedulerLock(LOCK, purpose="experiment4-development"):
        develop()
