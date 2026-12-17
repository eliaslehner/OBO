"""Freeze calibration and price before unlocking one paired Y-risk test."""
import argparse
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path
import secrets

from atomfab_gym.agents.reference import baseline
from experiment3.design import now, parallel
from y_lab.contract import (ATOMFAB_DIR, HACKATHON_DIR, planner_two, sha256_file,
                            software_versions, write_json_atomic, y_lab_code_hash)
from y_lab.run import SchedulerLock
from .analysis import LABELS, save
from .design import DEV_N, DEV_SEED, FACTORS, FITS, LOCK, N, OUTPUT, RUN, SRC, read, seeds
from .develop import select
from .environment import episode, laws, make_env, plan
from .policy import Policy, PricedGraph
from .train import TRAIN_SEED, jobs, validate

BLOCK = 100
FROZEN = ("models.json", "calibration.csv", "development.csv", "price.json")
CODE = ("__init__", "design", "environment", "policy", "calibrate", "train", "develop", "analysis", "run")


def inputs(root):
    return dict(code={n: sha256_file(SRC / f"{n}.py") for n in CODE},
                evidence={n: sha256_file(root / n) for n in FROZEN},
                protocol=sha256_file(OUTPUT / "PROTOCOL.md"),
                simulator=y_lab_code_hash(ATOMFAB_DIR / "atomfab_gym"),
                solver=y_lab_code_hash(HACKATHON_DIR / "experiment3"), y_lab=y_lab_code_hash())


def calibration_seeds(root):
    used = set()
    calibration = read(root / "models.json")
    for name, digest in calibration["sources"].items():
        if sha256_file(SRC / name) != digest:
            raise ValueError("Calibration source changed")
    for (f, j, s), m in zip(jobs(), calibration["models"], strict=True):
        validate(m)
        path = root / "probes" / f"{f}-{j}.json.gz"
        if ((f, j, s) != (m["factor"], m["fit"], m["seed"])
                or sha256_file(path) != m["trace_sha256"]):
            raise ValueError("Calibration provenance mismatch")
        with gzip.open(path) as file:
            for ep in json.load(file):
                if ep["seed"] in used:
                    raise ValueError("Duplicate calibration start seed")
                used.add(ep["seed"])
    return used


def freeze():
    if (RUN / "freeze.json").exists() or (RUN / "holdout.json").exists():
        raise ValueError("Study already frozen")
    with (RUN / "development.csv").open() as file:
        sweep = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(file)]
    choice = select(sweep)
    if choice != read(RUN / "price.json"):
        raise ValueError("Price differs from protocol")
    prior = OUTPUT.parent / "experiment3"
    excluded = set(read(prior / "freeze.json")["excluded"])
    excluded.update((read(prior / "holdout.json")["seed"], TRAIN_SEED, DEV_SEED, 49182))
    if calibration_seeds(RUN).intersection(seeds(DEV_SEED, DEV_N)):
        raise ValueError("Calibration overlapped with development")
    declaration = plan(N, "hybrid")
    receipt = dict(format="atomfab-hidden-rates-v1", frozen_utc=now(), inputs=inputs(RUN),
                   software=software_versions(), excluded=sorted(excluded), **choice,
                   plan=declaration.document(), plan_sha256=declaration.digest, scenarios=N,
                   methods=LABELS, models_per_rate=FITS, reported_law=laws(1),
                   actual_laws={str(f): laws(f) for f in FACTORS})
    print(write_json_atomic(RUN / "freeze.json", receipt))


def check(root):
    receipt = read(root / "freeze.json")
    if (receipt["inputs"] != inputs(root) or receipt["plan_sha256"] != plan(N, "hybrid").digest
            or receipt["price"] != read(root / "price.json")["price"]):
        raise ValueError("Frozen experiment inputs changed")
    return receipt


def unlock():
    receipt = check(RUN)
    path = RUN / "holdout.json"
    digest = sha256_file(RUN / "freeze.json")
    if not path.exists():
        seed = secrets.randbits(31)
        while seed in receipt["excluded"]:
            seed = secrets.randbits(31)
        write_json_atomic(path, dict(seed=seed, freeze_sha256=digest, unlocked_utc=now()))
    holdout = read(path)
    seed = holdout["seed"]
    test = set(seeds(seed, N))
    used = calibration_seeds(RUN) | set(seeds(DEV_SEED, DEV_N))
    # Gym uses the same prefix of the seed stream for shorter earlier panels.
    for previous in receipt["excluded"]:
        used.update(seeds(previous, N))
    if (holdout["freeze_sha256"] != digest or seed in receipt["excluded"]
            or len(test) != N or test.intersection(used)):
        raise ValueError("Inconsistent holdout or overlapping seeds")
    return seed


def controllers(root, factor):
    price = read(root / "freeze.json")["price"]
    models = [m for m in read(root / "models.json")["models"] if m["factor"] == factor]
    if [m["fit"] for m in models] != list(range(1, FITS + 1)):
        raise ValueError("Missing or reordered calibrations")
    with make_env(1) as env:
        graph = PricedGraph(env.reset(seed=DEV_SEED)[0])

    @lru_cache(None)
    def solver(assumption, penalty):
        return Policy(graph, assumption, penalty)

    # Rate labels only match the calibration batch to the stable instrument.
    # Only the two oracle controls receive the test factor as an assumption.
    panel = dict(planner_two=planner_two, planner=baseline("planner"),
                 nominal=solver(1., price), midpoint=solver(.5, price),
                 public=solver(1., 0.), oracle=solver(factor, price), oracle_free=solver(factor, 0.))
    for model in models:
        validate(model)
        j = model["fit"]
        panel[f"learned-{j}"] = solver(model["estimate"], price)
        panel[f"uncosted-{j}"] = solver(model["estimate"], 0.)
    return panel


def paired(env, declaration, policies, seed):
    """Run one path per distinct command sequence for these stateless policies.

    A follower shares a path only if its own commands agree to termination.
    Diverging followers restart from the same seed. No lookahead or rollouts
    are available inside a policy.
    """
    pending = dict(policies)
    groups = []
    while pending:
        leader, *followers = pending
        matched = dict.fromkeys(followers)

        def shared(obs):
            action = pending[leader](obs)
            for name in list(matched):
                if pending[name](obs) != action:
                    del matched[name]
            return action

        row = episode(env, declaration, shared, seed)
        labels = [leader, *matched]
        for name in labels:
            del pending[name]
        groups.append(dict(labels=labels, row=row))
    return groups


def expand(factor, groups):
    runs = {label: group["row"] for group in groups for label in group["labels"]}
    if runs.keys() != set(LABELS) or sum(len(g["labels"]) for g in groups) != len(LABELS):
        raise ValueError("Unexpected group membership")
    return dict(factor=factor, runs=runs)


def filename(root, factor, first):
    return root / "trajectories" / f"{factor}-{first:04d}.jsonl.gz"


def records(root=OUTPUT, factor=None):
    """Read the compressed paths and recover one row per method and scenario."""
    root = Path(root)
    holdout = read(root / "holdout.json")
    if holdout["freeze_sha256"] != sha256_file(root / "freeze.json"):
        raise ValueError("Holdout differs from freeze")
    scenario = seeds(holdout["seed"], N)
    for f in FACTORS if factor is None else (factor,):
        for i in range(0, N, BLOCK):
            with gzip.open(filename(root, f, i)) as file:
                for s, line in zip(scenario[i:i+BLOCK], file, strict=True):
                    entry = json.loads(line)
                    record = expand(f, entry["groups"])
                    if entry["factor"] != f or any(r["episode_seed"] != s for r in record["runs"].values()):
                        raise ValueError("Different scenario sequence")
                    yield record


@lru_cache(maxsize=2)
def compiled(factor):
    return controllers(RUN, factor)


def run_block(factor, first, test_seed):
    draws = seeds(test_seed, N)[first:first+BLOCK]
    path = filename(RUN, factor, first)
    if path.exists():
        return "already recorded"
    policies = compiled(factor)
    declaration = plan(N, "hybrid")
    count = 0
    temp = path.with_suffix(".tmp")
    with make_env(factor, "hybrid") as env, gzip.open(temp, "wt", compresslevel=5) as out:
        for seed in draws:
            groups = paired(env, declaration, policies, seed)
            count += len(groups)
            out.write(json.dumps(dict(factor=factor, groups=groups), separators=(",", ":"),
                                 allow_nan=False) + "\n")
    temp.replace(path)
    print(now(), factor, first, count, "distinct paths", flush=True)
    return count


def final():
    test_seed = unlock()
    (RUN / "trajectories").mkdir(exist_ok=True)
    parallel(run_block, [(f, i, test_seed) for f in FACTORS for i in range(0, N, BLOCK)])
    save(records(RUN), RUN, check(RUN)["price"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "final"))
    args = parser.parse_args()
    with SchedulerLock(LOCK, purpose="experiment4-" + args.stage):
        (freeze if args.stage == "freeze" else final)()
