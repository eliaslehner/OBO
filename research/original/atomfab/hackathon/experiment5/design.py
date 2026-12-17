"""Frozen inputs and controller identities shared by all stages."""
import csv
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np

from .compat import SchedulerLock
from experiment3.design import SEEDS, now
from experiment3.fit import rates
from experiment4.calibrate import estimate, PROBES
from experiment4.design import FACTORS, FITS, N, OUTPUT as FOUR, read, seeds
from y_lab.contract import ATOMFAB_DIR, HACKATHON_DIR, write_json_atomic

SRC = HACKATHON_DIR / "experiment5"
THREE = FOUR.parent / "experiment3"
OUTPUT = FOUR.parent / "experiment5"
RUN = ATOMFAB_DIR / "runs/experiment5"
LOCK = RUN / "scheduler.lock"
PRICE = .018
CAP = 9.18
GRID = tuple(i / 10_000 for i in sorted(set(range(0, 181, 5)) | set(range(150, 181))))
BOOTSTRAP = 517903
CALIBRATED = ("adaptive", "exp4", "uniform", "free")
GROUPS = {m: [f"{m}-{i}" for i in range(1, FITS + 1)] for m in CALIBRATED}
GROUPS["exp3"] = [f"exp3-{s}" for s in SEEDS]
GROUPS.update(planner_two=["planner_two"], planner=["planner"])
LABELS = [i for group in GROUPS.values() for i in group]


def digest(path):
    # The archived studies were frozen on macOS. Git may render CRLF on Windows.
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def archived(g):
    frozen = read(THREE / "freeze.json")
    with ZipFile(THREE / "fabrication.zip") as bundle:
        for seed in SEEDS:
            key = f"y-risk/{seed}.json"
            data = bundle.read("models/" + key)
            if sha256(data).hexdigest() != frozen["inputs"]["models"][key]:
                raise ValueError(f"Changed experiment 3 checkpoint {seed}")
            m = json.loads(data)
            if (m["target"], m["seed"]) != ("y-risk", seed):
                raise ValueError("Wrong checkpoint identity")
            yield seed, rates(m, g.prior)


def calibrations():
    if digest(FOUR / "models.json") != read(FOUR / "freeze.json")["inputs"]["evidence"]["models.json"]:
        raise ValueError("Changed experiment 4 estimates")
    models = read(FOUR / "models.json")["models"]
    keys = [(f, j) for f in FACTORS for j in range(1, FITS + 1)]
    if [(m["factor"], m["fit"]) for m in models] != keys:
        raise ValueError("Incorrect calibration batches")
    for m in models:
        if (m["exposure"] != PROBES or sum(m["counts"].values()) != PROBES
                or not np.isclose(estimate(m["counts"]), m["estimate"], rtol=0, atol=1e-14)):
            raise ValueError("Invalid probe count or estimate")
    return models
