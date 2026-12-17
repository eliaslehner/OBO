"""Freeze the experiment, draw once and record paired hybrid trajectories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
import multiprocessing
import secrets

from .compat import prepare_md
from .design import (ATOMFAB_DIR, BOOTSTRAP, FACTORS, FOUR, GROUPS, HACKATHON_DIR,
                     LABELS, LOCK, N, OUTPUT, RUN, SRC, THREE, SchedulerLock, calibrations,
                     digest, now, read, seeds, write_json_atomic)
from .tables import choices, controllers
from experiment4.environment import make_env, plan
from experiment4.run import paired
from y_lab.contract import sha256_file, software_versions

BLOCK = 100
EVIDENCE = ("development.csv", "prices.json", "bounds.csv", "starts.csv", "tables.json")
CODE = ("__init__", "compat", "design", "solver", "develop", "tables", "run", "analysis")


def tree_hash(folder):
    h = sha256()
    for path in sorted(folder.rglob("*"), key=lambda p: p.relative_to(folder).as_posix()):
        if path.suffix in (".py", ".json") and "__pycache__" not in path.parts:
            h.update(path.relative_to(folder).as_posix().encode() + b"\0")
            h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def inputs(root):
    for prior in (THREE, FOUR):
        if digest(prior / "freeze.json") != read(prior / "holdout.json")["freeze_sha256"]:
            raise ValueError(f"Broken provenance in {prior.name}")
    return dict(code={n: digest(SRC / f"{n}.py") for n in CODE},
                evidence={n: digest(root / n) for n in EVIDENCE},
                protocol=digest(OUTPUT / "PROTOCOL.md"),
                previous={p.name: digest(p / "freeze.json") for p in (THREE, FOUR)},
                archived=sha256_file(THREE / "fabrication.zip"),
                calibrations=digest(FOUR / "models.json"),
                simulator=tree_hash(ATOMFAB_DIR / "atomfab_gym"),
                dependencies={n: tree_hash(HACKATHON_DIR / n)
                              for n in ("experiment3", "experiment4", "y_lab")})


def exclude():
    previous = set(read(FOUR / "freeze.json")["excluded"])
    previous.update((read(FOUR / "holdout.json")["seed"], BOOTSTRAP, 16800117))
    return sorted(previous)


def validate_draw(seed, excluded):
    used = set(excluded)
    used.update(range(21773145, 21773245))  # Local hardware checks.
    for s in excluded:
        used.update(seeds(s, N))
    for model in calibrations():
        path = FOUR / "probes" / f"{model['factor']}-{model['fit']}.json.gz"
        if sha256_file(path) != model["trace_sha256"]:
            raise ValueError("Changed probe trace")
        used.add(model["seed"])
        with gzip.open(path) as file:
            used.update(ep["seed"] for ep in json.load(file))
    test = seeds(seed, N)
    if seed in used or len(set(test)) != N or used.intersection(test):
        raise ValueError("Reused or duplicate scenario seed")
    return test


def freeze():
    if (RUN / "freeze.json").exists() or (RUN / "holdout.json").exists():
        raise ValueError("Study already frozen")
    choices(RUN)
    hashes = read(RUN / "tables.json")["tables"]
    for f in FACTORS:
        controllers(f, hashes)
    declaration = plan(N, "hybrid")
    receipt = dict(format="atomfab-adaptive-v1", frozen_utc=now(), inputs=inputs(RUN),
                   plan=declaration.document(), plan_sha256=declaration.digest,
                   factors=FACTORS, groups=GROUPS, excluded=exclude(), software=software_versions())
    print(write_json_atomic(RUN / "freeze.json", receipt))


def check(root):
    receipt = read(root / "freeze.json")
    if (receipt["inputs"] != inputs(root) or receipt["plan_sha256"] != plan(N, "hybrid").digest
            or receipt["groups"] != GROUPS or receipt["factors"] != list(FACTORS)
            or receipt["excluded"] != exclude()):
        raise ValueError("Frozen experiment inputs changed")
    return receipt


def draws(root, *, unlock=False):
    receipt = check(root)
    path = root / "holdout.json"
    frozen = digest(root / "freeze.json")
    if unlock and not path.exists():
        seed = secrets.randbits(31)
        while seed in receipt["excluded"]:
            seed = secrets.randbits(31)
        validate_draw(seed, receipt["excluded"])
        write_json_atomic(path, dict(seed=seed, freeze_sha256=frozen, unlocked_utc=now()))
    holdout = read(path)
    if holdout["freeze_sha256"] != frozen:
        raise ValueError("Holdout differs from freeze")
    return validate_draw(holdout["seed"], receipt["excluded"])


def filename(root, factor, first):
    return root / "trajectories" / f"{factor}-{first:04d}.jsonl.gz"


def batch(job):
    f, series, indices = job
    prepare_md()
    policies = controllers(f, read(RUN / "tables.json")["tables"])
    declaration = plan(N, "hybrid")
    with make_env(f, "hybrid") as env:
        for i in indices:
            path = filename(RUN, f, i)
            if path.exists():
                continue
            temp = path.with_suffix(".tmp")
            count = 0
            with gzip.open(temp, "wt", encoding="utf-8", compresslevel=5) as out:
                for seed in series[i:i+BLOCK]:
                    groups = paired(env, declaration, policies, seed)
                    count += len(groups)
                    out.write(json.dumps(dict(factor=f, groups=groups), separators=(",", ":"),
                                         allow_nan=False) + "\n")
            temp.replace(path)
            print(now(), f, i, count, "paths", flush=True)


def records(root, series, factors=FACTORS):
    for f in factors:
        for i in range(0, N, BLOCK):
            with gzip.open(filename(root, f, i)) as file:
                for seed, line in zip(series[i:i+BLOCK], file, strict=True):
                    entry = json.loads(line)
                    groups = entry["groups"]
                    runs = {label: group["row"] for group in groups for label in group["labels"]}
                    if (entry["factor"] != f or set(runs) != set(LABELS)
                            or sum(len(group["labels"]) for group in groups) != len(LABELS)
                            or any(row["episode_seed"] != seed for row in runs.values())):
                        raise ValueError("Panel or seed mismatch")
                    yield f, seed, groups


def final():
    series = draws(RUN, unlock=True)
    (RUN / "trajectories").mkdir(exist_ok=True)
    jobs = [(f, series, list(range(i, N, BLOCK*2))) for f in reversed(FACTORS)
            for i in (0, BLOCK)]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(batch, jobs))
    from .analysis import save
    save(records(RUN, draws(RUN)), RUN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "final"))
    args = parser.parse_args()
    with SchedulerLock(LOCK, purpose="experiment5-" + args.stage):
        (freeze if args.stage == "freeze" else final)()
