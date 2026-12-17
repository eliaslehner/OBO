"""Rebuild tables, replay every command and reproduce the archived statistics."""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import analysis, bounds
from .run import (CASES, LABELS, LOCK, N, OUTPUT, RUN, SchedulerLock, checked_panel,
                  declaration, digest, draws, environment, prepare_md, records)
from experiment4.environment import episode
from experiment4.verify import replay_path


def replay(root, case):
    policies = checked_panel(root, case)
    fast = declaration(case)
    counts, samples = Counter(), []
    with environment(fast) as env:
        for _, groups in records(root, case):
            if len(samples) < 2:
                samples.append({k: group["row"] for group in groups for k in group["labels"]})
            for group in groups:
                labels, row = group["labels"], group["row"]
                replay_path(env, fast, policies, labels, row)
                steps = row["frames"][1:]
                counts.update(paths=1, trials=len(labels), decisions=len(steps)*len(labels),
                              commands=len(steps), swaps=sum(int(m["relaxation_fs"]) for m in steps))
    if counts["trials"] != N * len(LABELS):
        raise ValueError(f"Incomplete replay for {case}")
    prepare_md()
    hybrid = declaration(case, "hybrid")
    with environment(hybrid) as env:
        for sample in samples:
            for name in LABELS:
                row = sample[name]
                actual = episode(env, hybrid, policies[name], row["episode_seed"])
                if actual != row:
                    raise ValueError(f"Hybrid replay differs for {case}, {name}")
                counts.update(hybrid_checks=1)
    return counts


def verify(root):
    series = draws(root)
    total = Counter()
    for case in CASES:
        counts = replay(root, case)
        print(case, dict(counts), flush=True)
        total.update(counts)
    with TemporaryDirectory(dir=RUN) as temp:
        out = Path(temp)
        analysis.save(root, out)
        bounds.save(out)
        for name in ("summary", "contrasts", "site11", "bounds", "relaxed",
                     "model_expectations", "starts"):
            if digest(out / f"{name}.csv") != digest(root / f"{name}.csv"):
                raise ValueError(f"Changed {name}.csv")
    if series != draws(root):
        raise ValueError("Changed holdout")
    print("Verified", dict(total), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    with SchedulerLock(LOCK, purpose="experiment6-verify"):
        verify(parser.parse_args().root)
