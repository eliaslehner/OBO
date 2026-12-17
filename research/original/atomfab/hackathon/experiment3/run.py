"""Validate on development scenarios, freeze, then unlock a single test draw."""
import argparse
import secrets

from y_lab.contract import (ATOMFAB_DIR, HACKATHON_DIR, REPO_ROOT, make_evaluation_plan,
                            sha256_file, software_versions, write_json_atomic, y_lab_code_hash)
from y_lab.run import SchedulerLock
from .design import (DEV_SEED, EPISODES, LOCK, MODELS, OUTPUT, PANELS, RUN, SEEDS, SRC,
                     TARGETS, now, parallel, read)
from .panel import evaluate_panel, merge, validate

FREEZE = RUN / "freeze.json"
HOLDOUT = RUN / "holdout.json"


def inputs():
    return dict(models={str(f.relative_to(MODELS)): sha256_file(f)
                        for f in sorted(MODELS.rglob("*.json"))},
                protocol=sha256_file(OUTPUT / "PROTOCOL.md"),
                code={f: sha256_file(SRC / f) for f in ("design.py", "fit.py", "policy.py",
                                                         "panel.py", "run.py")},
                previous=sha256_file(HACKATHON_DIR / "experiment2/policy.py"),
                y_lab=y_lab_code_hash(), simulator=y_lab_code_hash(ATOMFAB_DIR / "atomfab_gym"))


def trial(target, panel, stage, seed):
    plan = make_evaluation_plan(target, episodes=EPISODES[stage][target])
    path = RUN / stage / target / f"{panel}.json"
    if path.exists():
        report = read(path)
    else:
        report = evaluate_panel(MODELS, plan, target, panel, seed)
        validate(report, plan, seed)
        write_json_atomic(path, report)
    return len(report["runs"]) * plan.episodes


def load_pair(target, stage, seed):
    plan = make_evaluation_plan(target, episodes=EPISODES[stage][target])
    a, b = (read(RUN / stage / target / f"{p}.json") for p in PANELS)
    return merge(a, b, plan, seed), b["memory"]


def run(stage, seed):
    parallel(trial, [(t, p, stage, seed) for t in TARGETS for p in PANELS])
    for target in TARGETS:
        rows, _ = load_pair(target, stage, seed)
        print(target, len(rows), "distinct controllers, planner matched across panels", flush=True)


def develop():
    if FREEZE.exists() or HOLDOUT.exists():
        raise ValueError("Already frozen")
    prior = REPO_ROOT / "results/experiment2"
    earlier = set(read(prior / "freeze.json")["excluded"]) | {read(prior / "holdout.json")["seed"]}
    if DEV_SEED in (earlier | set(SEEDS)) or earlier.intersection(SEEDS):
        raise ValueError("Overlapping seeds")
    original = inputs()
    for target in TARGETS:
        for seed in SEEDS:
            if read(MODELS / target / f"{seed}.json")["fit_sha256"] != original["code"]["fit.py"]:
                raise ValueError("Fit code has changed")
    receipt = RUN / "development-inputs.json"
    if receipt.exists() and read(receipt) != original:
        raise ValueError("Changed inputs for development")
    write_json_atomic(receipt, original)
    run("dev", DEV_SEED)
    if inputs() != original:
        raise ValueError("Inputs changed during development")
    write_json_atomic(FREEZE, dict(primary="reach vs planner_two on y-risk", frozen_utc=now(),
                                   dev_seed=DEV_SEED, episodes=EPISODES, inputs=original,
                                   excluded=sorted(earlier | {DEV_SEED} | set(SEEDS)),
                                   software=software_versions(),
                                   development={str(p.relative_to(RUN)): sha256_file(p)
                                                for p in sorted((RUN / "dev").rglob("*.json"))}))


def final():
    frozen = read(FREEZE)
    if frozen["inputs"] != inputs() or any(
            sha256_file(RUN / p) != digest for p, digest in frozen["development"].items()):
        raise ValueError("Inputs or development reports changed")
    if not HOLDOUT.exists():
        seed = secrets.randbits(31)
        while seed in frozen["excluded"]:
            seed = secrets.randbits(31)
        write_json_atomic(HOLDOUT, dict(seed=seed, freeze_sha256=sha256_file(FREEZE), unlocked_utc=now()))
    record = read(HOLDOUT)
    if record["freeze_sha256"] != sha256_file(FREEZE) or record["seed"] in frozen["excluded"]:
        raise ValueError("Inconsistent holdout record")
    print("Test draw", record, flush=True)
    run("final", record["seed"])
    if inputs() != frozen["inputs"]:
        raise ValueError("Inputs changed during testing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "final"))
    with SchedulerLock(LOCK, purpose="experiment3-evaluation"):
        (develop if parser.parse_args().stage == "dev" else final)()
