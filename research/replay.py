"""Strict live checks of the supplementary studies. Run in the recorded CPU environment."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import zip_longest

from prepare import BASE, prepare, read


def compare(expected, actual, key, label):
    if actual == expected:
        return
    for i, (a, b) in enumerate(zip_longest(expected[key], actual[key])):
        if a != b:
            raise ValueError(f"{label}, {key} index {i}: expected {a}, observed {b}")
    raise ValueError(f"{label}: different outcome outside {key}")


def placement():
    from experiment6 import run
    from experiment4.environment import episode

    run.prepare_md()
    series = run.seeds(read(run.OUTPUT / "holdout.json")["seed"], run.N)
    for case in run.CASES:
        panel = run.checked_panel(run.OUTPUT, case)
        plan = run.declaration(case, "hybrid")
        with run.environment(plan) as env, gzip.open(run.filename(run.OUTPUT, case, 0)) as data:
            for i, seed in enumerate(series[:2]):
                groups = json.loads(next(data))
                rows = {method: g["row"] for g in groups for method in g["labels"]}
                for method, controller in panel.items():
                    observed = episode(env, plan, controller, seed)
                    compare(rows[method], observed, "frames", (case, method, i+1, seed))
        print(case, "six hybrid episodes matched")


def physical():
    from experiment8 import run

    draws = run.draw()
    planned = [meta for job in run.jobs(draws) if job[2:4] == (0, "conservative") and job[-2] == 0
               for meta in run.metas(job) if meta["index"] == 0]
    if len(planned) != 56:
        raise ValueError("Unexpected physical replay plan")
    with gzip.open(BASE / "pulses.jsonl.gz") as data:
        for meta, line in zip(planned, data, strict=True):
            compare(json.loads(line), run.evaluate(meta), "steps", meta)
    print("56 physical episodes matched")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        prepare(Path(temp) / "study")
        placement()
        physical()
