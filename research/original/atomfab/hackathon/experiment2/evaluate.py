"""Run development, freeze one candidate, then unlock the holdout exactly once."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import secrets

from atomfab_gym.evaluation.policy import evaluate
from y_lab.contract import (fixed_two, make_evaluation_plan, planner_two, sha256_file,
                            software_versions, write_json_atomic, y_lab_code_hash)
from y_lab.run import SchedulerLock
from .fit import CFG, JOBS, LOCK, RESULTS, RUN, folder, parallel, read
from .policy import ARMS, load_policies

DEV_SEED = 464963930
COUNTS = {"dev": 96, "final": 400}
FREEZE = RUN / "freeze.json"
UNLOCK = RUN / "holdout.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def hashes():
    return {f"{t}/{s}/{name}": sha256_file(folder(t, s) / name)
            for t, s in JOBS for name in ("router.json", "features.json", "training.json")}


def sources():
    here = Path(__file__).parent
    return {**{p: sha256_file(here / p) for p in ("policy.py", "fit.py", "evaluate.py")},
            "y_lab": y_lab_code_hash(), "protocol": sha256_file(RESULTS / "experiment2/PROTOCOL.md")}


def run_evaluation(root, plan, seed, selected):
    policies = load_policies(root)
    others = {arm: p for arm, p in policies.items() if arm != selected}
    report = evaluate(plan, policies[selected], seed=seed, baselines=CFG["baselines"],
                      comparators=dict(others, fixed_two=fixed_two, planner_two=planner_two),
                      agent_description=f"Experiment 2 / {selected}", training=read(root / "training.json"))
    report["arm"] = selected
    report["diagnostics"] = {name: dict(p.stats) for name, p in policies.items()}
    return report


def runs(report):
    return {report["arm"] if name == "policy" else name: rows
            for name, rows in report["runs"].items()}


def validate(report, target, reference=None):
    """Match the scenario stream, including persistent silicon slot order."""
    rows = runs(report)
    if set(rows) != {*ARMS, *CFG["baselines"], *CFG["comparators"]}:
        raise ValueError("Incomplete method panel")
    n = report["declaration"]["episodes"]
    for name, episodes in rows.items():
        starts = [(e["episode_seed"], e["initial"], e["frames"][0]["sites_by_slot"])
                  for e in episodes]
        if len(episodes) != n or len({s[0] for s in starts}) != n:
            raise ValueError("Wrong number of episode seeds")
        if reference is None:
            reference = starts
        if starts != reference:
            raise ValueError(f"{name} has unmatched scenarios")
        for i, episode in enumerate(episodes):
            m = episode["metrics"]
            if not m["valid"] or m["invalid_actions"] or m["protected_violations"]:
                raise ValueError(f"{name} invalid at episode {i}")
            if target == "y" and name in ARMS and episode["frames"] != rows["router"][i]["frames"]:
                raise ValueError(f"Standard Y changed at episode {i}")
        if name in ARMS:
            stats = report["diagnostics"][name]
            if stats["calls"] != sum(e["metrics"]["actions"] for e in episodes):
                raise ValueError(f"Action count mismatch for {name}")
            if stats["proposed"] - stats["overrides"] != stats["sent"]:
                raise ValueError(f"Override count mismatch for {name}")
    return reference


def trial(target, train_seed, stage, seed, selected):
    root = folder(target, train_seed)
    plan = make_evaluation_plan(target, episodes=COUNTS[stage])
    path = root / f"{stage}.json"
    if path.exists():
        report = read(path)
        if (report["evaluation_seed"], report["arm"], report["declaration_sha256"]) != (
                seed, selected, plan.digest):
            raise ValueError(f"Stale {stage} file")
    else:
        report = run_evaluation(root, plan, seed, selected)
        validate(report, target)
        write_json_atomic(path, report)
    return report["summaries"]["policy"]["valid_episodes"]


def ranking(totals):
    return sorted(ARMS, key=lambda a: (-totals[a]["complete"], totals[a]["damage"],
                                       totals[a]["exposure"]))


def check_stage(stage):
    totals = {a: dict(complete=0, damage=0, exposure=0) for a in ARMS}
    for target in CFG["targets"]:
        reference = None
        for seed in CFG["train"]["seeds"]:
            report = read(folder(target, seed) / f"{stage}.json")
            reference = validate(report, target, reference)
            if target == "y-risk":
                for arm, episodes in runs(report).items():
                    if arm in totals:
                        for e in episodes:
                            m = e["metrics"]
                            totals[arm]["complete"] += int(m["exact_completion"])
                            totals[arm]["damage"] += m["damage_events"]
                            totals[arm]["exposure"] += m["exposure"]
    return totals


def develop():
    if FREEZE.exists() or UNLOCK.exists():
        raise SystemExit("Development is already frozen")
    old = read(RESULTS / "selection.json")
    excluded = set(old["excluded_seeds"]) | {old["final_seed"]}
    code = sources()
    if DEV_SEED in excluded or code["y_lab"] != old["provenance"]["code_hash"]["y_lab_sha256"]:
        raise ValueError("Overlapping seeds or changed lab code")
    for t, s in JOBS:
        root = folder(t, s)
        if read(root / "training.json")["policy_sha256"] != code["policy.py"]:
            raise ValueError("Training and evaluation policy differ")
        if sha256_file(root / "router.json") != old["frozen_checkpoints_sha256"][f"train/{t}/route_q/shaped/{s}"]:
            raise ValueError("Archived policy changed")
    before = hashes()
    parallel(trial, "dev", DEV_SEED, "router")
    totals = check_stage("dev")
    if hashes() != before or sources() != code:
        raise ValueError("Inputs changed during development")
    freeze = dict(frozen_utc=now(), selected=ranking(totals)[0], primary="features minus router on y-risk",
                  dev_seed=DEV_SEED, episodes=COUNTS, excluded=sorted(excluded | {DEV_SEED}),
                  dev_y_risk=totals, checkpoints=before, sources=code, software=software_versions())
    write_json_atomic(FREEZE, freeze)
    print("Frozen", freeze["selected"], totals)


def final():
    frozen = read(FREEZE)
    if hashes() != frozen["checkpoints"] or sources() != frozen["sources"]:
        raise ValueError("Inputs differ from freeze")
    if not UNLOCK.exists():
        seed = secrets.randbits(31)
        while seed in frozen["excluded"]:
            seed = secrets.randbits(31)
        write_json_atomic(UNLOCK, dict(seed=seed, unlocked_utc=now(), freeze_sha256=sha256_file(FREEZE)))
    holdout = read(UNLOCK)
    if holdout["freeze_sha256"] != sha256_file(FREEZE) or holdout["seed"] in frozen["excluded"]:
        raise ValueError("Holdout record mismatch")
    print("Locked holdout", holdout, flush=True)
    parallel(trial, "final", holdout["seed"], frozen["selected"])
    check_stage("final")
    if hashes() != frozen["checkpoints"] or sources() != frozen["sources"]:
        raise ValueError("Inputs changed during final evaluation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=COUNTS)
    with SchedulerLock(LOCK, purpose="experiment2-evaluation"):
        (develop if parser.parse_args().stage == "dev" else final)()
