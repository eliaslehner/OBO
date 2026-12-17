"""Materialize only the selected tables. Cross-check CUDA against frozen CPU code."""
import argparse
import csv
from hashlib import sha256

import numpy as np

from .design import (CAP, GRID, LABELS, LOCK, PRICE, RUN, SchedulerLock, archived,
                     calibrations, now, read, write_json_atomic)
from .develop import select
from .solver import Cuda, Table, cpu, graph, shifted, switched
from atomfab_gym.agents.reference import baseline
from y_lab.contract import planner_two


def choices(root):
    selected = read(root / "prices.json")
    with (root / "development.csv").open(newline="") as file:
        sweep = iter(csv.DictReader(file))
        for m, choice in zip(calibrations(), selected, strict=True):
            rows = [{k: float(v) for k, v in next(sweep).items()} for _ in GRID]
            if ([r["price"] for r in rows] != list(GRID)
                    or any(r[k] != m[k] for r in rows for k in ("estimate", "factor", "fit"))
                    or dict(select(rows), feasible=choice["exposure"] <= CAP) != choice):
                raise ValueError("Price selection differs from the protocol")
        if next(sweep, None) is not None:
            raise ValueError("Unexpected extra prices")
    return selected


def materialize(root, use_cuda=False):
    """The machine-specific cache stays outside the archived experiment."""
    g = graph()
    gpu = Cuda(g) if use_cuda else None
    cache = RUN / "tables"
    cache.mkdir(parents=True, exist_ok=True)
    hashes = {}

    def solve(law, price):
        reference = cpu(g, law, price)
        if gpu is None:
            return reference[0]
        candidate = gpu(g, law, price)
        np.testing.assert_array_equal(candidate[0], reference[0])
        np.testing.assert_array_equal(candidate[1], reference[1])
        return candidate[0]

    def store(name, table):
        hashes[name] = sha256(table).hexdigest()
        np.save(cache / name, table, allow_pickle=False)

    for seed, law in archived(g):
        store(f"exp3-{seed}", solve(law, 0.))
    for row in choices(root):
        f, j = row["factor"], row["fit"]
        law = shifted(g.prior, row["estimate"])
        tables = {p: solve(law, p) for p in sorted({PRICE, row["price"], 0.})}
        empty, occupied = tables[row["price"]], tables[PRICE]
        store(f"{f}-adaptive-{j}", switched(g, empty, occupied))
        store(f"{f}-uniform-{j}", empty)
        store(f"{f}-exp4-{j}", occupied)
        store(f"{f}-free-{j}", tables[0.])
        print(now(), "checked tables", f, j, flush=True)
    return hashes


def controllers(factor, hashes):
    g = graph()
    panel = dict(planner_two=planner_two, planner=baseline("planner"))
    for label in LABELS:
        if label in panel:
            continue
        key = label if label.startswith("exp3-") else f"{factor}-{label}"
        table = np.load(RUN / "tables" / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        if (table.dtype != np.uint8 or table.shape != (19, 33, len(g.sites))
                or sha256(table).hexdigest() != hashes[key]):
            raise ValueError(f"Changed decision table {key}")
        panel[label] = Table(g, table)
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    with SchedulerLock(LOCK, purpose="experiment5-tables"):
        if (RUN / "freeze.json").exists():
            raise ValueError("Tables already frozen")
        hashes = materialize(RUN, args.cuda)
        write_json_atomic(RUN / "tables.json", dict(tables=hashes, cuda_checked=args.cuda))
