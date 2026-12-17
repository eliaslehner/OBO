"""Exploratory counts after observing a repeated return in the test replays."""
from collections import Counter

from .analysis import METHODS, SEEDS, interval, metrics, save
from .evaluate import runs
from .fit import RUN, folder, read


def reversals(episode):
    """Count overlapping A-B-A triples of occupancies. A miss alone is not a return."""
    sites = [f["sites"] for f in episode["frames"]]
    return sum(a == c and a != b for a, b, c in zip(sites, sites[1:], sites[2:]))


def diagnostics(reports):
    totals = {name: Counter() for name in METHODS}
    for report in reports:
        for name, rows in runs(report).items():
            for e in rows:
                n = reversals(e)
                reason = e["metrics"]["termination"]
                totals[name].update(trials=1, complete=int(reason == "complete"),
                                    damage=int(reason == "synthetic_damage"),
                                    budget=int(reason == "exposure_budget"),
                                    action_limit=int(reason == "action_limit"),
                                    with_return=int(n > 0), with_repeated_returns=int(n >= 2),
                                    budget_with_return=int(reason == "exposure_budget" and n > 0),
                                    budget_with_repeated_returns=int(reason == "exposure_budget" and n >= 2))
    return [dict(method=name, **counts) for name, counts in totals.items()]


def damage_deltas(reports):
    pairs = [runs(r) for r in reports]
    original = [metrics(panel["router"])["damage"] for panel in pairs]
    for arm in ("features", "filter", "both", "planner_two"):
        yield dict(method=arm, reference="router", **interval([
            metrics(panel[arm])["damage"] - baseline
            for panel, baseline in zip(pairs, original, strict=True)]))


if __name__ == "__main__":
    reports = [read(folder("y-risk", s) / "final.json") for s in SEEDS]
    save(RUN / "exploratory_returns.csv", diagnostics(reports))
    save(RUN / "exploratory_damage.csv", list(damage_deltas(reports)))
