"""Preserve Gym's hybrid _episode and paired random streams, distribute blocks."""
import argparse
import csv
import gzip
import json
import secrets
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from atomfab_gym.agents.reference import baseline
from atomfab_gym.evaluation.policy import EvaluationPlan, _episode
from experiment5.compat import prepare_md
from experiment5.run import tree_hash
from experiment6.run import excluded
from y_lab.contract import software_versions
from .design import OUT, SRC, SEEDS, plans, validation_plans, env_for, seeds, sha, now, write
from .policy import Policy, features
from .references import METHODS, load_controllers

BLOCK = 100
CHECKPOINTS = OUT / "checkpoints"
LABELS = [f"agent-{s}" for s in SEEDS] + list(METHODS)
FIELDS = "case method fit index seed initial valid complete damage exposure actions accuracy_pct inference_s termination final_distance".split()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def model(seed, variant="combined", step=2048):
    return Policy.load(CHECKPOINTS/f"{variant}-{seed}-{step}.npz")


def inputs():
    files = [OUT / k for k in ("split.json","PROTOCOL.md","references/manifest.json")]
    for folder in ("checkpoints", "buffers", "plans"):
        files.extend(p for p in (OUT / folder).iterdir() if p.is_file())
    for case, p in (plans() | validation_plans()).items():
        assert EvaluationPlan.load(OUT / "plans" / f"{case}.json").digest == p.digest
    return dict(code={n: sha(SRC / f"{n}.py") for n in
                ("design","collect","policy","train","evaluate","references")},
                simulator=tree_hash(SRC.parents[1] / "atomfab_gym"),
                dependencies={n: tree_hash(SRC.parent/n) for n in ("experiment3","experiment4","experiment5","experiment6","y_lab")},
                hashes={p.relative_to(OUT).as_posix():sha(p) for p in sorted(files)})


def val_seeds(case):
    return seeds(7719000 + int(case[1:]), validation_plans()[case].episodes)


def used_seeds():
    used = excluded()
    used.update(seeds(read(OUT.parent/"experiment6/holdout.json")["seed"],4000))
    for seed in SEEDS:
        with np.load(OUT / f"buffers/{seed}.npz") as data:
            used.update(map(int, data["root"]))
    for case in validation_plans():
        used.update(val_seeds(case))
    return used


def freeze():
    if any((OUT / f).exists() for f in ("freeze.json","holdout.json")):
        raise FileExistsError("Already frozen")
    start = read(OUT/"buffers/start.json")
    assert start["protocol"] == sha(OUT/"PROTOCOL.md") and start["split"] == sha(OUT/"split.json")
    for seed in SEEDS:
        for r in read(CHECKPOINTS/f"{seed}.json"):
            path = CHECKPOINTS / f"{r['method']}-{seed}-{r['updates']}.npz"
            assert r["sha256"] == sha(path)
            Policy.load(path)
    for p in plans().values():
        load_controllers(p)
    write(OUT / "freeze.json", dict(inputs=inputs(), software=software_versions(), labels=LABELS,
        controller="combined", updates=2048, seeds=SEEDS, frozen_utc=now()))
    print("Frozen", now())


def draw():
    if read(OUT/"freeze.json")["inputs"] != inputs():
        raise ValueError("Frozen experiment inputs differ")
    used = used_seeds()
    path = OUT/"holdout.json"
    if not path.exists():
        roots = {case:secrets.randbits(63) for case in plans()}
        write(path,dict(freeze=sha(OUT/"freeze.json"),roots=roots,drawn_utc=now()))
    d = read(path)
    assert d["freeze"] == sha(OUT/"freeze.json")
    for case,p in plans().items():
        series = seeds(d["roots"][case],p.episodes)
        if len(set(series)) != p.episodes or used.intersection(series):
            raise ValueError("Repeated scenario")
        used.update(series)
    return d["roots"]


def paired(env, p, panel, seed):
    """Stateless controllers can share one complete trajectory if identical.

    Random always runs separately and gets Gym's exact episode-index RNG.
    Nonmatching deterministic followers restart with the very same seed.
    """
    pending = dict(panel)
    groups = []
    if "random" in pending:
        row = _episode(env, p, pending.pop("random"), seed)
        groups.append(dict(labels=["random"],row=row))
    while pending:
        leader, *others = pending
        matched = dict.fromkeys(others)
        def shared(obs):
            enc = {}
            def decide(label):
                policy = pending[label]
                if not isinstance(policy,Policy):
                    return policy(obs)
                if policy.blind not in enc:
                    enc[policy.blind] = features(obs,policy.blind)
                return policy.decide(*enc[policy.blind])
            a = decide(leader)
            for k in list(matched):
                if decide(k) != a:
                    del matched[k]
            return a
        row = _episode(env,p,shared,seed)
        labels = [leader, *matched]
        for k in labels:
            del pending[k]
        groups.append(dict(labels=labels,row=row))
    for group in groups:
        r = group["row"]
        if r["initial"] != groups[0]["row"]["initial"] or r["episode_seed"] != seed:
            raise ValueError("Unpaired scenario")
    return groups


def trial(case, method, fit, index, r):
    m = r["metrics"]
    return (case, method, fit, index, r["episode_seed"], " ".join(map(str,r["initial"])),
            int(m["valid"]), int(m["exact_completion"]), int(m["damage_events"] > 0),
            m["exposure"], m["actions"], m["accuracy_pct"], m["inference_s"],
            m["termination"], m["final_distance"])


def filename(case, start):
    return OUT / "trajectories" / f"{case}-{start:04d}.jsonl.gz"


@lru_cache(maxsize=1)
def setup(case):
    prepare_md()
    p = plans()[case]
    env = env_for(p)
    panel = {f"agent-{s}":model(s) for s in SEEDS} | load_controllers(p)
    return p, env, panel


def block(job):
    case, first, series = job
    path = filename(case, first)
    if path.exists():
        return
    p, env, panel = setup(case)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as f:
        for i, seed in enumerate(series,first):
            panel["random"] = baseline("random", seed=i)
            groups = paired(env,p,panel,seed)
            f.write(json.dumps(groups, separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(path)
    print(now(), case, first+len(series), flush=True)


def records(case):
    p = plans()[case]
    series = seeds(read(OUT/"holdout.json")["roots"][case], p.episodes)
    for first in range(0,len(series),BLOCK):
        with gzip.open(filename(case,first)) as f:
            for seed,line in zip(series[first:first+BLOCK],f,strict=True):
                groups = json.loads(line)
                if (sorted(k for g in groups for k in g["labels"]) != sorted(LABELS) or
                        any(g["row"]["episode_seed"] != seed for g in groups)):
                    raise ValueError("Incorrect scenario or controllers")
                yield groups


def summarize():
    with gzip.open(OUT/"trials.csv.gz","wt", newline="",compresslevel=5) as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for case in plans():
            for i, groups in enumerate(records(case)):
                for group in groups:
                    for key in group["labels"]:
                        method, _, fit = key.partition("-")
                        writer.writerow(trial(case,method,int(fit or 0),i,group["row"]))
            print(case, "complete", flush=True)


def final(workers):
    roots = draw()
    (OUT / "trajectories").mkdir(exist_ok=True)
    jobs = []
    for case,p in plans().items():
        s = seeds(roots[case],p.episodes)
        jobs.extend((case,i,s[i:i+BLOCK]) for i in range(0,len(s),BLOCK)
                    if not filename(case,i).exists())
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))
    summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","final","summarize"))
    parser.add_argument("--workers",type=int,default=16)
    args = parser.parse_args()
    if args.stage == "final":
        final(args.workers)
    else:
        freeze() if args.stage == "freeze" else summarize()
