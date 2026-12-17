"""Reproduce the probes and all policy decisions, then spot-check full MD replays."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from atomfab_gym import FabricationEnv
from y_lab.contract import assert_legal_action
from y_lab.run import BoundedWorkerPool
from .analysis import LABELS
from .calibrate import fit
from .design import DEV_N, DEV_SEED, FACTORS, N, OUTPUT, read, seeds
from .environment import episode, make_env, plan
from .run import calibration_seeds, check, controllers, records

SPOT = ("learned-1", "planner", "public")


def probes(root, factors):
    """Re-fit from independent fast resets, including starts without a probe."""
    counts = Counter()
    for model in read(root / "models.json")["models"]:
        factor, i = model["factor"], model["fit"]
        if factor not in factors:
            continue
        path = root / "probes" / f"{factor}-{i}.json.gz"
        rerun = fit(factor, model["seed"], backend="fast")
        trace = json.loads(gzip.decompress(path.read_bytes()))
        # calibration_seeds() checks the archived hybrid backend and MD swap count.
        if (rerun.pop("trace") != trace or rerun.pop("backend") != "fast"
                or rerun.pop("md_swaps") != 0
                or any(model[k] != value for k, value in rerun.items())):
            raise ValueError(f"Changed calibration run for {path.name}")
        counts.update(models=1, probes=rerun["exposure"], probe_episodes=len(trace))
    return counts


def fixed_site_row(row):
    """Check MD accounting before removing the one field absent at fixed sites."""
    frames = [row["frames"][0]]
    for saved in row["frames"][1:]:
        frame = saved.copy()
        swapped = frame["event"] in ("exchange", "unintended")
        if frame.pop("relaxation_fs") != (1. if swapped else 0.):
            raise ValueError(f"Invalid relaxation at seed {row['episode_seed']}")
        frames.append(frame)
    return dict(row, frames=frames)


def replay_path(env, declaration, policies, labels, row):
    """Make every controller decide afresh on the same live Gym observation."""
    for name in labels:
        if hasattr(policies[name], "reset"):
            policies[name].reset()
    commands = iter(frame["action"] for frame in row["frames"][1:])

    def decide(obs):
        command = next(commands)
        for name in labels:
            chosen = assert_legal_action(obs, policies[name](obs))
            if chosen != command:
                raise ValueError(f"{name} chose {chosen}, expected {command}")
        return command

    actual = episode(env, declaration, decide, row["episode_seed"])
    if actual != fixed_site_row(row):
        raise ValueError(f"Changed fast trajectory for {labels} at seed {row['episode_seed']}")


def spot_checks(env, policies, samples):
    """Fresh reset, controller call and hybrid simulation per label, without sharing."""
    declaration = plan(N, "hybrid")
    for runs in samples:
        for name in SPOT:
            row = runs[name]
            actual = episode(env, declaration, policies[name], row["episode_seed"])
            if actual != row:
                raise ValueError(f"Changed hybrid trajectory for {name} at seed {row['episode_seed']}")
    return len(SPOT) * len(samples)


def verify_factor(root, factor):
    policies = controllers(root, factor)
    if set(policies) != set(LABELS):
        raise ValueError("Unexpected policy set")
    declaration = plan(N)
    counts, samples = Counter(), []
    with make_env(factor) as env:
        # records() checks every episode seed and label against the frozen draw.
        for record in records(root, factor=factor):
            runs = record["runs"]
            if len(samples) < 2:
                samples.append(runs)
            paths = defaultdict(list)
            # records() preserves one object per archived command path.
            for name, row in runs.items():
                paths[id(row)].append(name)
            for labels in paths.values():
                row = runs[labels[0]]
                replay_path(env, declaration, policies, labels, row)
                counts.update(fast_paths=1, trials=len(labels),
                              decisions=len(labels) * row["metrics"]["actions"])
    if counts["trials"] != N * len(LABELS):
        raise ValueError(f"Expected {N} scenarios at f={factor}")
    with make_env(factor, "hybrid") as env:
        counts["hybrid_direct"] = spot_checks(env, policies, samples)
    if factor == 1:
        # Exercise the unmodified Gym environment in addition to the wrapper.
        with FabricationEnv(declaration.structure, declaration.settings, backend="hybrid") as env:
            counts["gym_nominal_direct"] = spot_checks(env, policies, samples)
    print(f"Verified f={factor}", dict(counts), flush=True)
    return counts


def verify(root=OUTPUT, factor=None):
    root = Path(root)
    receipt = check(root)
    used = calibration_seeds(root) | set(seeds(DEV_SEED, DEV_N))
    for previous in receipt["excluded"]:
        used.update(seeds(previous, N))
    test = set(seeds(read(root / "holdout.json")["seed"], N))
    if len(test) != N or test.intersection(used):
        raise ValueError("Duplicate or reused scenario seeds")
    factors = FACTORS if factor is None else (factor,)
    total = probes(root, factors)
    print("Verified calibration", dict(total), flush=True)
    with BoundedWorkerPool(min(2, len(factors))) as pool:
        results = [pool.submit(verify_factor, root, f) for f in factors]
        for result in results:
            total.update(result.result())
    if check(root) != receipt:
        raise ValueError("Frozen experiment changed during replay")
    print("Verified experiment 4", json.dumps(total, sort_keys=True), flush=True)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--factor", type=float, choices=FACTORS)
    args = parser.parse_args()
    verify(args.root, args.factor)
