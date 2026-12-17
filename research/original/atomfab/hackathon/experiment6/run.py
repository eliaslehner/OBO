"""Freeze both placements and collect paired trajectories from unmodified Gym."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import secrets

from .policy import CASES, LABELS, N, controllers, declaration, environment, graph
from experiment5.compat import SchedulerLock, prepare_md
from experiment5.design import (ATOMFAB_DIR, FOUR, OUTPUT as FIVE, THREE, calibrations,
                                digest, now, read, seeds, write_json_atomic)
from experiment5.run import tree_hash
from experiment4.run import paired
from y_lab.contract import sha256_file, software_versions

SRC = Path(__file__).parent
OUTPUT = FIVE.parent / "experiment6"
RUN = ATOMFAB_DIR / "runs/experiment6"
LOCK = RUN / "scheduler.lock"
BLOCK = 250


def inputs():
    return dict(code={n: digest(SRC / f"{n}.py") for n in
                      ("__init__", "policy", "run", "analysis", "bounds")},
                libraries={n: tree_hash(SRC.parent / n) for n in
                           ("experiment3", "experiment4", "experiment5", "y_lab")},
                gym=tree_hash(ATOMFAB_DIR / "atomfab_gym"),
                archive=sha256_file(THREE / "fabrication.zip"),
                protocol=digest(OUTPUT / "PROTOCOL.md"),
                previous=digest(FIVE / "holdout.json"),
                plans={case: declaration(case, "hybrid").digest for case in CASES},
                methods=list(LABELS))


def fingerprints(panel):
    return {key: sha256(value.table).hexdigest() for key, value in panel.items()
            if hasattr(value, "table")}


def freeze():
    if (RUN / "freeze.json").exists() or (RUN / "holdout.json").exists():
        raise ValueError("This run is already frozen")
    tables = {case: fingerprints(controllers(graph(case))) for case in CASES}
    receipt = dict(inputs=inputs(), tables=tables, software=software_versions(),
                   plans={case: declaration(case, "hybrid").document() for case in CASES},
                   frozen_utc=now())
    print(write_json_atomic(RUN / "freeze.json", receipt), flush=True)


def excluded():
    """Reserve earlier panels, probe specimens, bootstrap and hardware checks."""
    holdout = read(FIVE / "holdout.json")
    if digest(FIVE / "freeze.json") != holdout["freeze_sha256"]:
        raise ValueError("Changed experiment 5 freeze")
    previous = [*read(FIVE / "freeze.json")["excluded"], holdout["seed"], 620570]
    used = set(previous) | set(range(21773145, 21773245))
    for seed in previous:
        used.update(seeds(seed, 800))
    for model in calibrations():
        path = FOUR / "probes" / f"{model['factor']}-{model['fit']}.json.gz"
        if sha256_file(path) != model["trace_sha256"]:
            raise ValueError("Changed calibration trace")
        used.add(model["seed"])
        with gzip.open(path) as file:
            used.update(ep["seed"] for ep in json.load(file))
    return used


def draws(root, *, unlock=False):
    frozen = root / "freeze.json"
    if read(frozen)["inputs"] != inputs():
        raise ValueError("Changed experiment inputs")
    path = root / "holdout.json"
    used = excluded()
    if unlock and not path.exists():
        seed = secrets.randbits(31)
        while seed in used:
            seed = secrets.randbits(31)
        write_json_atomic(path, dict(seed=seed, freeze_sha256=digest(frozen), unlocked_utc=now()))
    draw = read(path)
    series = seeds(draw["seed"], N)
    if (draw["freeze_sha256"] != digest(frozen) or draw["seed"] in used
            or len(set(series)) != N or used.intersection(series)):
        raise ValueError("Invalid or overlapping test draw")
    return series


def filename(root, case, first):
    return root / "trajectories" / f"{case}-{first:04d}.jsonl.gz"


def records(root, case):
    series = draws(root)
    for i in range(0, N, BLOCK):
        with gzip.open(filename(root, case, i)) as file:
            for seed, line in zip(series[i:i+BLOCK], file, strict=True):
                groups = json.loads(line)
                labels = [label for group in groups for label in group["labels"]]
                if (sorted(labels) != sorted(LABELS)
                        or any(group["row"]["episode_seed"] != seed for group in groups)):
                    raise ValueError(f"Scenario mismatch in {case} at {seed}")
                yield seed, groups


def checked_panel(root, case):
    panel = controllers(graph(case))
    if fingerprints(panel) != read(root / "freeze.json")["tables"][case]:
        raise ValueError(f"Changed policy for {case}")
    return panel


def collect(case, series):
    prepare_md()
    plan = declaration(case, "hybrid")
    panel = checked_panel(RUN, case)
    with environment(plan) as env:
        for i in range(0, N, BLOCK):
            path = filename(RUN, case, i)
            if path.exists():
                continue
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=5) as out:
                for seed in series[i:i+BLOCK]:
                    groups = paired(env, plan, panel, seed)
                    out.write(json.dumps(groups, separators=(",", ":"), allow_nan=False) + "\n")
            tmp.replace(path)
            print(now(), case, min(i + BLOCK, N), flush=True)


def final():
    from .analysis import save
    series = draws(RUN, unlock=True)
    (RUN / "trajectories").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(collect, CASES, [series] * len(CASES)))
    for row in save(RUN)["summary"]:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "final"))
    stage = parser.parse_args().stage
    with SchedulerLock(LOCK, purpose="experiment6-" + stage):
        (freeze if stage == "freeze" else final)()
