"""Evaluate the fixed checkpoints on seen training resets and unseen validation tasks."""
import csv
import gzip
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from collections import defaultdict
import numpy as np
from atomfab_gym import FabricationEnv, RunSettings
from atomfab_gym.evaluation.policy import EvaluationPlan
from experiment5.compat import prepare_md
from .design import OUT, SEEDS, VARIANTS, design, training, validation_plans, now
from .train import MILESTONES
from .evaluate import FIELDS, CHECKPOINTS, model, paired, read, trial, val_seeds

PROBES = 5


def validate(seed):
    prepare_md()
    log = read(CHECKPOINTS/f"{seed}.json")
    checkpoints = {(name,step):model(seed,name,step) for name in VARIANTS for step in MILESTONES}
    with np.load(OUT/f"buffers/{seed}.npz") as data:
        goals = training()
        roots = [int(data["root"][np.flatnonzero(data["index"]==i)[0]]) for i in range(len(goals))]
    meta = read(OUT/f"buffers/{seed}.json")
    metrics = defaultdict(list)
    full = []
    probe = []
    with ExitStack() as stack:
        chosen = [None]
        def sample(rng):
            return chosen[0]
        envs = {d:stack.enter_context(FabricationEnv(design("train",goals[0][0]),
                RunSettings(d,18,32),targets=sample,si_slots=6,backend="hybrid")) for d in (2,3,4)}
        for index, ((sites,d), root) in enumerate(zip(goals,roots,strict=True)):
            chosen[0] = design(str(index),sites)
            p = EvaluationPlan(chosen[0],RunSettings(d,18,32),backend="hybrid",si_slots=6)
            for group in paired(envs[d],p,checkpoints,root):
                for key in group["labels"]:
                    row = group["row"]
                    metrics[key,"train"].append(row["metrics"]["exact_completion"])
                    probe.append((*key, *trial("training",key[0],seed,index,row)))
        print(now(), seed, "training probes",flush=True)
        for case,p in validation_plans().items():
            chosen[0] = p.structure
            for i,root in enumerate(val_seeds(case)):
                panel = checkpoints if i < PROBES else {k:v for k,v in checkpoints.items() if k[1]==MILESTONES[-1]}
                for group in paired(envs[3],p,panel,root):
                    for key in group["labels"]:
                        row = group["row"]
                        if i < PROBES:
                            metrics[key,"val"].append(row["metrics"])
                            probe.append((*key, *trial(case,key[0],seed,i,row)))
                        if key[1]==MILESTONES[-1]:
                            full.append(trial(case,key[0],seed,i,row))
            print(now(),seed,case,flush=True)
    for r in log:
        key = r["method"],r["updates"]
        val = metrics[key,"val"]
        valid = [m for m in val if m["valid"]]
        assert len(metrics[key,"train"])==len(goals) and len(val)==PROBES*4
        r.update(train_complete=np.mean(metrics[key,"train"]),
                 validation_complete=np.mean([m["exact_completion"] for m in val]),
                 validation_damage=np.mean([m["damage_events"] for m in valid]),
                 validation_exposure=np.mean([m["exposure"] for m in valid]),
                 steps=meta["steps"],collection_s=meta["seconds"])
    return log, full, probe


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(validate, SEEDS))
    with (OUT/"training.csv").open("w",newline="") as file:
        writer = csv.DictWriter(file, results[0][0][0].keys())
        writer.writeheader()
        for log,_,_ in results:
            writer.writerows(log)
    for i,name in ((1,"validation"), (2,"probes")):
        with gzip.open(OUT/f"{name}.csv.gz","wt",newline="") as file:
            writer = csv.writer(file)
            writer.writerow(FIELDS if i==1 else ["updates", *FIELDS])
            for output in results:
                writer.writerows(output[i] if i==1 else [r[1:] for r in output[i]])
