"""Recover the archived controls and train six matched origin-aware routers."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from y_lab.contract import (ATOMFAB_DIR, REPO_ROOT, load_config, make_env, sha256_file,
                            write_json_atomic, y_lab_code_hash)
from y_lab.rewards import shaped
from y_lab.run import BoundedWorkerPool, SchedulerLock
from .policy import load_policies, train

CFG = load_config()
JOBS = [(target, seed) for target in CFG["targets"] for seed in CFG["train"]["seeds"]]
RESULTS = REPO_ROOT / "results"
RUN = ATOMFAB_DIR / "runs" / "experiment2"
LOCK = RUN / "scheduler.lock"


def read(path):
    return json.loads(Path(path).read_text())


def folder(target, seed):
    return RUN / target / str(seed)


def parallel(fn, *args):
    with BoundedWorkerPool(2) as pool:
        futures = [pool.submit(fn, target, seed, *args) for target, seed in JOBS]
        for (target, seed), future in zip(JOBS, futures):
            result = future.result()
            print(target, seed, result, flush=True)


def fit(target, seed):
    old = read(RESULTS / "selection.json")
    root = folder(target, seed)
    root.mkdir(exist_ok=True, parents=True)
    label = f"train/{target}/route_q/shaped/{seed}"
    baseline = root / "router.json"
    with ZipFile(RESULTS / "evidence.zip") as archive:
        baseline.write_bytes(archive.read(label + "/checkpoint.json"))
    if sha256_file(baseline) != old["frozen_checkpoints_sha256"][label]:
        raise ValueError(f"Control hash mismatch for {label}")
    with make_env(target, reward_fn=shaped) as env:
        meta = train(env, seed, CFG["train"]["steps"], root / "features.json")
    policies = load_policies(root)
    base = policies["router"].table
    if not meta["md_verified_swaps"] or base.training_steps != meta["steps"]:
        raise ValueError("Mismatched training budget or missing MD checks")
    if target == "y":
        augmented = policies["features"].table.q
        if len(augmented) != len(base.q) or any(
                not np.array_equal(v, augmented[k + "|leave=00"]) for k, v in base.q.items()):
            raise ValueError("Standard Y should reproduce the original Q table exactly")
    meta.update(target=target, router_states=len(base.q), reward="shaped",
                backend=CFG["backend"], router_source=label, policy_sha256=sha256_file(Path(__file__).with_name("policy.py")))
    write_json_atomic(root / "training.json", meta)
    return meta["states"], meta["md_verified_swaps"]


if __name__ == "__main__":
    with SchedulerLock(LOCK, purpose="experiment2-fit"):
        if (RUN / "freeze.json").exists():
            raise SystemExit("These fits are frozen. Reproduce in a clean checkout.")
        if y_lab_code_hash() != read(RESULTS / "selection.json")["provenance"]["code_hash"]["y_lab_sha256"]:
            raise SystemExit("The original lab code has changed")
        parallel(fit)
