"""Replay archived decisions, check the tight bounds and reproduce the CSV tables."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .analysis import save
from .compat import prepare_md
from .design import FACTORS, LABELS, LOCK, N, OUTPUT, RUN, SchedulerLock, digest, read
from .develop import exact_law, forward, start_mass
from .run import draws, records
from .solver import cpu, graph
from .tables import choices, controllers, materialize
from experiment4.environment import episode, make_env, plan
from experiment4.verify import replay_path


def verify_bounds(root):
    g = graph()
    starts = start_mass(g)
    with (root / "bounds.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    checked = 0
    for f in FACTORS:
        group = [r for r in rows if float(r["factor"]) == f]
        law = exact_law(g, f)
        # Recompute the prices certifying both exposure caps and the inverse bound.
        tight = [min(group, key=lambda r: float(r[k])) for k in ("upper_10_pct", "upper_968_pct")]
        tight.append(max(group, key=lambda r: float(r["min_build_for_80"] or "-inf")))
        for row in tight:
            price = float(row["price"])
            table, value = cpu(g, law, price)
            m = forward(g, table, law, starts)
            v = starts @ value
            np.testing.assert_allclose(
                [v, v, 100*(v + price*10), 100*(v + price*9.68)],
                [m["completion_pct"]/100 - price*m["exposure"], float(row["score"]),
                 float(row["upper_10_pct"]), float(row["upper_968_pct"])], rtol=0, atol=1e-10)
            if price and abs((.8-v)/price - float(row["min_build_for_80"])) > 1e-9:
                raise ValueError("Invalid inverse bound")
            checked += 1
    return checked


def replay(root, series, factor, hashes):
    policies = controllers(factor, hashes)
    counts, samples = Counter(), []
    declaration = plan(N)
    with make_env(factor) as env:
        for _, seed, groups in records(root, series, (factor,)):
            if len(samples) < 2:
                samples.append({n: g["row"] for g in groups for n in g["labels"]})
            for group in groups:
                labels, row = group["labels"], group["row"]
                replay_path(env, declaration, policies, labels, row)
                steps = len(row["frames"]) - 1
                counts.update(paths=1, trials=len(labels), decisions=steps*len(labels),
                              path_commands=steps,
                              swaps=sum(int(m["relaxation_fs"]) for m in row["frames"][1:]))
    if counts["trials"] != N*len(LABELS):
        raise ValueError("Incomplete panel")
    prepare_md()
    with make_env(factor, "hybrid") as env:
        for sample in samples:
            for name in ("adaptive-1", "exp3-401", "exp4-1", "uniform-1"):
                row = sample[name]
                actual = episode(env, plan(N, "hybrid"), policies[name], row["episode_seed"])
                if row != actual:
                    raise ValueError(f"Different hybrid path for {name}")
                counts.update(direct_hybrid=1)
    return counts


def verify(root=OUTPUT, *, rebuild=True):
    series = draws(root)
    choices(root)
    hashes = read(root / "tables.json")["tables"]
    if rebuild and materialize(root) != hashes:
        raise ValueError("Rebuilt CPU tables differ")
    total = Counter(bound_checks=verify_bounds(root))
    print("Checked model bounds", flush=True)
    for f in FACTORS:
        counts = replay(root, series, f, hashes)
        total.update(counts)
        print(f, dict(counts), flush=True)
    with TemporaryDirectory(dir=RUN) as temp:
        path = Path(temp)
        for name in save(records(root, series), path):
            if digest(path / f"{name}.csv") != digest(root / f"{name}.csv"):
                raise ValueError(f"Changed {name} CSV")
    if series != draws(root):
        raise ValueError("Test draw changed")
    print("Verified", dict(total), flush=True)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--reuse-cache", action="store_true", help="Verify existing hashed tables")
    args = parser.parse_args()
    with SchedulerLock(LOCK, purpose="experiment5-verify"):
        verify(args.root, rebuild=not args.reuse_cache)
