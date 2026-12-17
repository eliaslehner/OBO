"""Fit isolated calibration blocks and retain evidence of every probe."""
import csv
import gzip
import json

from experiment3.design import parallel
from y_lab.contract import sha256_file, write_json_atomic
from y_lab.run import SchedulerLock
from .calibrate import PROBES, estimate, fit
from .design import FACTORS, FITS, LOCK, RUN, SRC, read, seeds

TRAIN_SEED = 74206123


def collect(factor, fit_id, seed):
    model = fit(factor, seed)
    path = RUN / "probes" / f"{factor}-{fit_id}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(model.pop("trace")).encode(), mtime=0))
    model.update(factor=factor, fit=fit_id, trace_sha256=sha256_file(path))
    write_json_atomic(RUN / "fits" / f"{factor}-{fit_id}.json", model)
    return model["estimate"]


def jobs():
    stream = iter(seeds(TRAIN_SEED, FITS * len(FACTORS)))
    return [(f, j, next(stream)) for f in FACTORS for j in range(1, FITS + 1)]


def validate(model):
    counts = model["counts"]
    if (model["estimate"] != estimate(counts) or model["backend"] != "hybrid"
            or model["md_swaps"] != counts["exchange"] + counts["unintended"]
            or sum(counts.values()) != PROBES or model["exposure"] != PROBES):
        raise ValueError("Invalid calibration record")


def train():
    if (RUN / "freeze.json").exists():
        raise ValueError("Calibration closed")
    sources = {n: sha256_file(SRC / n) for n in ("calibrate.py", "environment.py", "train.py", "design.py")}
    parallel(collect, jobs())
    models, rows = [], []
    for f, j, s in jobs():
        model = read(RUN / "fits" / f"{f}-{j}.json")
        validate(model)
        if (model["factor"], model["fit"], model["seed"]) != (f, j, s):
            raise ValueError("Wrong calibration stream")
        models.append(model)
        rows.append(dict(factor=f, fit=j, seed=s, estimate=model["estimate"],
                         absolute_error=abs(f - model["estimate"]), **model["counts"],
                         episodes=model["episodes"], exposure=model["exposure"], md_swaps=model["md_swaps"]))
    if any(sha256_file(SRC / n) != digest for n, digest in sources.items()):
        raise ValueError("Training sources changed")
    write_json_atomic(RUN / "models.json", dict(sources=sources, models=models))
    with (RUN / "calibration.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with SchedulerLock(LOCK, purpose="experiment4-training"):
        train()
