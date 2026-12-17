"""Extract fabrication.zip. Run python fabrication_policy.py [--all --workers 12]."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
if (HERE / "atomfab/hackathon").is_dir():
    sys.path.insert(0,str(HERE / "atomfab/hackathon"))
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var] = "1"

from atomfab_gym.agents.reference import baseline
from atomfab_gym.evaluation.policy import EvaluationPlan, _episode
from experiment5.compat import prepare_md
from experiment7.design import OUT, SEEDS, SRC, plans, sha, seeds, env_for
from experiment7.policy import Policy

AGENTS = tuple(f"agent-{seed}" for seed in SEEDS)
CONTROLS = ("random","greedy","dose_aware")
BLOCK = 100
PREVIEW = 4


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_policy(seed=7103):
    """The same checkpoint accepts any of the ten fixed evaluation plans."""
    name = f"checkpoints/combined-{seed}-2048.npz"
    path = OUT / name
    if sha(path) != read(OUT/"freeze.json")["inputs"]["hashes"][name]:
        raise ValueError(f"Changed checkpoint {name}")
    return Policy.load(path)


def update_digest(h, name, row):
    """Include every event, slot, dose, relaxation and metric except machine timings."""
    metrics = {k:v for k,v in row["metrics"].items() if k not in ("inference_s","simulator_s","episode_s")}
    data = [name, dict(row,metrics=metrics)]
    h.update(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n")


def panel_digest(h, rows, preview):
    for name in AGENTS + (CONTROLS if preview else ()):
        update_digest(h,name,rows[name])


def integrity():
    frozen = read(OUT/"freeze.json")
    holdout = read(OUT/"holdout.json")
    if sha(OUT/"freeze.json") != holdout["freeze"]:
        raise ValueError("Wrong evaluation draw")
    for module,digest in frozen["inputs"]["code"].items():
        if sha(SRC/(module+".py")) != digest:
            raise ValueError("Changed source " + module)
    for name,digest in frozen["inputs"]["hashes"].items():
        if sha(OUT/name) != digest:
            raise ValueError("Changed input " + name)
    for case, p in plans().items():
        if p.digest != EvaluationPlan.load(OUT/"plans"/f"{case}.json").digest:
            raise ValueError("Changed plan " + case)
    return holdout


@lru_cache(maxsize=1)
def setup(case):
    prepare_md()
    p = EvaluationPlan.load(OUT/"plans"/f"{case}.json")
    return p,env_for(p),{k:load_policy(s) for k,s in zip(AGENTS,SEEDS)}


def replay(env, p, policies, seed):
    """Call each reloaded policy independently. Only identical full paths are shared."""
    pending = policies.copy()
    rows = {}
    while pending:
        leader,*others = pending
        matching = dict.fromkeys(others)
        def command(obs):
            a = pending[leader](obs)
            for k in list(matching):
                if pending[k](obs) != a:
                    del matching[k]
            return a
        row = _episode(env,p,command,seed)
        if row["metrics"]["termination"] in ("policy_error","invalid"):
            raise ValueError(row["metrics"]["invalid_reason"])
        for name in (leader,*matching):
            rows[name] = row
            del pending[name]
    return rows


def rerun(job):
    case, first, series, preview, expected = job
    p,env,panel = setup(case)
    h = hashlib.sha256()
    for i,seed in enumerate(series,first):
        rows = replay(env,p,panel,seed)
        if preview:
            for name in CONTROLS:
                rows[name] = _episode(env,p,baseline(name,seed=i),seed)
        panel_digest(h,rows,preview)
    if h.hexdigest() != expected:
        raise ValueError(f"Trajectory mismatch on {case} at block {first}")
    return case,len(series)*(len(AGENTS)+len(CONTROLS)*int(preview))


def verify(all_rows=False, workers=2):
    draw = integrity()
    index = read(OUT/"digests.json")
    jobs = []
    for case,p in plans().items():
        series = seeds(draw["roots"][case],p.episodes)
        if all_rows:
            for i in range(0,len(series),BLOCK):
                jobs.append((case,i,series[i:i+BLOCK],False,index[case][str(i)]))
        else:
            jobs.append((case,0,series[:PREVIEW],True,index[case]["preview"]))
    # In the extracted submission also verify the full starter-format
    # demonstration, including all 4,000 scenarios for the primary fit.
    if (HERE/"report.json").is_file():
        report = read(HERE/"report.json")
        p = EvaluationPlan.load(HERE/"evaluation-plan.json")
        case = p.structure.name
        if (p.digest != plans()[case].digest or p.digest != report["declaration_sha256"]
                or report["training"] != read(HERE/"training.json")
                or report["evaluation_seed"] != draw["roots"][case]
                or report["training"]["backend"] != "hybrid"):
            raise ValueError("Inconsistent root report")
        rows = report["runs"]
        series = seeds(report["evaluation_seed"],p.episodes)
        if any(len(x)!=p.episodes for x in rows.values()):
            raise ValueError("Incomplete report")
        for i in range(0,p.episodes,BLOCK):
            h=hashlib.sha256()
            for j in range(i,min(i+BLOCK,p.episodes)):
                if any(x[j]["episode_seed"]!=series[j] for x in rows.values()):
                    raise ValueError("Unpaired archived runs")
                panel_digest(h,{k:rows["policy" if k==AGENTS[0] else k][j] for k in AGENTS},False)
            if h.hexdigest()!=index[case][str(i)]:
                raise ValueError("Changed starter-format record")
            if not all_rows:
                jobs.append((case,i,series[i:i+BLOCK],False,h.hexdigest()))
    start = time.perf_counter()
    totals = {}
    with ProcessPoolExecutor(workers) as pool:
        for case,n in pool.map(rerun,jobs):
            totals[case] = totals.get(case,0)+n
    print("Verified hybrid trajectories by task",totals)
    print("Total",sum(totals.values()),"elapsed seconds",round(time.perf_counter()-start,2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true",help="All five agent fits on every test scenario")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("ATOMFAB_WORKERS","2")))
    args = parser.parse_args()
    verify(args.all,args.workers)
