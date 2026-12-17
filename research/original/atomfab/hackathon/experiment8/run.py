"""Freeze before drawing test seeds. Resume at atomic trajectory block boundaries."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from functools import lru_cache
import gzip
import hashlib
from itertools import product
import json
import secrets

import numpy as np
from . import OUT, ROOT, SRC, SEEDS, TASKS, SCENARIOS, VOLTS
from .policy import Network
from .train import VAL, training_cases, training_hash

METHODS = ("random", "greedy", "greedy_1s", "greedy_5s", "dose_aware", "ctmc_planner", "oracle_ctmc")
PANEL = [(m, 0) for m in METHODS] + [("phys_rl", s) for s in SEEDS]
BLOCK = 10
FIELDS = "panel task variant scenario kev budget index seed method fit complete damage dwell_s electrons steps termination distance".split()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    data = path.read_bytes()
    if path.suffix in (".py", ".md", ".json", ".csv"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def create(path, data):
    with path.open("xb") as file:
        file.write((json.dumps(dict(data, utc=datetime.now(timezone.utc).isoformat()), indent=2) + "\n").encode())


def inputs():
    from experiment5.run import tree_hash
    simulator = ROOT / "atomfab/atomfab_gym"
    files = list(SRC.glob("*.py")) + [OUT / f"checkpoints/{s}.npz" for s in SEEDS]
    files += [OUT / n for n in ("PROTOCOL.md", "selection.json", "training.csv", "validation.csv")]
    files += [OUT / "initial" / n for n in ("README.md", "freeze.json", "holdout.json", "digests.json")]
    files += [simulator / "data" / f"{n}.json" for n in
              ("compact_layouts", "interaction_parameters", "literature_parameters")]
    files += list((simulator / "data").glob("*.tersoff"))
    files += [ROOT / "research/experiment8" / f"{n}.json" for n in ("queries", "trace")]
    return dict(simulator=tree_hash(simulator),
                files={p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)})


def freeze():
    from y_lab.contract import software_versions
    if (OUT / "holdout.json").exists():
        raise FileExistsError("Draw already present")
    selection = read(OUT / "selection.json")
    if selection["inputs"] != training_hash():
        raise ValueError("Training protocol or policy implementation changed")
    for s in SEEDS:
        Network.load(OUT / f"checkpoints/{s}.npz")
        if selection["models"][str(s)]["selected"] not in (600, 1200):
            raise ValueError("Invalid selection")
    for name in ("analysis", "plot", "report", "verify", "mechanism", "impact", "test_experiment8"):
        if not (SRC / f"{name}.py").is_file():
            raise FileNotFoundError(name)
    create(OUT / "freeze.json", dict(inputs=inputs(), software=software_versions(), fits=SEEDS))
    print("Frozen", sha(OUT / "freeze.json"))


def excluded():
    from experiment7.evaluate import used_seeds, plans, seeds
    used = used_seeds()
    roots = read(OUT.parent / "experiment7/holdout.json")["roots"]
    for case, p in plans().items():
        used.update(seeds(roots[case], p.episodes))
    used.update(roots.values())
    used.add(read(OUT.parent / "experiment6/holdout.json")["seed"])
    pilot = read(OUT.parent / "experiment6/followup/pilot/holdout.json")
    used.update(pilot["seeds"])
    used.add(pilot["root"])
    follow = read(OUT.parent / "experiment6/followup/holdout.json")
    previous = read(OUT / "initial/holdout.json")
    if previous["freeze"] != sha(OUT / "initial/freeze.json"):
        raise ValueError("Invalid initial receipt")
    for series in previous["seeds"].values():
        used.update(series)
    used.update(follow["seeds"])
    used.update([follow["root"], 8410, 8440, 88008, 88009, *SEEDS])
    used.update(int(s.generate_state(1)[0]) for s in np.random.SeedSequence(88009).spawn(8))
    used.update(r[3] for r in VAL)
    for fit in SEEDS:
        used.update(r[3] for r in training_cases(fit))
    return used


def cells():
    for t, v, s in product(TASKS, range(2), SCENARIOS):
        yield ("primary", t, v, s)
    for t, v in product(TASKS[1:], range(2)):
        yield ("voltage", t, v, "conservative")


def draw(unlock=False):
    path = OUT / "holdout.json"
    frozen = OUT / "freeze.json"
    if read(frozen)["inputs"] != inputs():
        raise ValueError("Frozen experiment inputs differ")
    used = excluded()
    keys = ["-".join(map(str, cell)) for cell in cells()]
    if unlock and not path.exists():
        draws = {}
        for key in keys:
            draws[key] = []
            while len(draws[key]) < 100:
                seed = secrets.randbits(63)
                if seed not in used:
                    used.add(seed)
                    draws[key].append(seed)
        create(path, dict(freeze=sha(frozen), seeds=draws))
        used = excluded()
    record = read(path)
    if record["freeze"] != sha(frozen) or set(record["seeds"]) != set(keys):
        raise ValueError("Wrong draw receipt or cells")
    result = {}
    for key, cell in zip(keys, cells(), strict=True):
        series = record["seeds"][key]
        if len(series) != 100 or len(set(series)) != 100 or used.intersection(series):
            raise ValueError("Seed collision or incomplete panel")
        used.update(series)
        result[cell] = series
    return result


@lru_cache(None)
def model(fit):
    return Network.load(OUT / f"checkpoints/{fit}.npz")


@lru_cache(maxsize=1)
def authorized_panel():
    frozen = OUT / "freeze.json"
    record = read(OUT / "holdout.json")
    if read(frozen)["inputs"] != inputs() or record["freeze"] != sha(frozen):
        raise ValueError("Frozen experiment inputs differ")
    return record["seeds"], read(OUT / "selection.json")["prior"]


def feature_prior(method, planner_prior):
    """Keep the learned representation fixed at the training prior."""
    return "conservative" if method == "phys_rl" else planner_prior


def evaluate(meta):
    from .episodes import episode
    args = {k: meta[k] for k in FIELDS[:10]}
    series, prior = authorized_panel()
    key = "-".join(str(args[k]) for k in FIELDS[:4])
    if series[key][args["index"]] != args["seed"]:
        raise ValueError("Unregistered scenario")
    fit = args["fit"]
    return episode(**args, split="held_out", trace=True, model=model(fit) if fit else None,
                   prior=feature_prior(args["method"], prior))


def demo():
    from .episodes import episode
    return episode(TASKS[1], 0, "conservative", VAL[32][3], "ctmc_planner",
                   split="validation", trace=True, prior=read(OUT / "selection.json")["prior"])


def jobs(draws):
    for (panel, task, variant, scenario), series in draws.items():
        settings = [(60, "fixed")] if panel == "primary" else product(VOLTS, ("fixed", "scaled"))
        for kev, budget in settings:
            for i in range(0, 100, BLOCK):
                yield (panel, task, variant, scenario, kev, budget, i, series[i:i+BLOCK])


def path_for(job):
    return OUT / "trajectories" / ("-".join(map(str, job[:-1])) + ".jsonl.gz")


def metas(job):
    panel, task, variant, scenario, kev, budget, start, series = job
    methods = PANEL if panel == "primary" else [("ctmc_planner", 0)]
    for i, seed in enumerate(series, start):
        for method, fit in methods:
            yield dict(panel=panel, task=task, variant=variant, scenario=scenario, kev=kev,
                       budget=budget, index=i, seed=seed, method=method, fit=fit)


def block(job):
    path = path_for(job)
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3, newline="") as file:
        for meta in metas(job):
            file.write(json.dumps(evaluate(meta), separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(path)


def records(job):
    with gzip.open(path_for(job), "rt", encoding="utf-8") as file:
        for line, meta in zip(file, metas(job), strict=True):
            record = json.loads(line)
            if any(record["trial"][k] != v for k, v in meta.items()):
                raise ValueError(f"Mismatched record {meta}")
            yield record


def summarize(draws):
    dest = OUT / "trials.csv.gz"
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
        writer.writeheader()
        for job in jobs(draws):
            writer.writerows(r["trial"] for r in records(job))
    tmp.replace(dest)


def final(workers):
    draws = draw(unlock=True)
    (OUT / "trajectories").mkdir(exist_ok=True)
    todo = [job for job in jobs(draws) if not path_for(job).exists()]
    # Start long low-energy scaled runs early to avoid a tail of slow blocks.
    todo.sort(key=lambda j: (j[0] == "voltage" and j[5] == "scaled" and j[4] <= 57) is False)
    print("Blocks to run", len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(block, job) for job in todo]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            if i % 10 == 0:
                print(datetime.now(timezone.utc).isoformat(), i, "/", len(todo), flush=True)
    summarize(draw())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "final", "summarize"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "final":
        final(args.workers)
    elif args.stage == "freeze":
        freeze()
    else:
        summarize(draw())
