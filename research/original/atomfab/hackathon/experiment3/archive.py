"""Package the final policies and perform a standalone, offline verification."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from atomfab_gym.evaluation.policy import export_report
from y_lab.contract import (HACKATHON_DIR, REPO_ROOT, WORKER_ENV_VARS, make_evaluation_plan,
                            sha256_file, write_json_atomic)
from .design import EPISODES, MODELS, OUTPUT, PANELS, RUN, SRC, TARGETS, read
from .run import FREEZE, HOLDOUT, inputs, load_pair

ARCHIVE = OUTPUT / "fabrication.zip"


def location(target, panel):
    return Path("." if target == "y-risk" else "y") / ("." if panel == "reach" else "controls")


def build():
    frozen = read(FREEZE)
    holdout = read(HOLDOUT)
    if frozen["inputs"] != inputs() or holdout["freeze_sha256"] != sha256_file(FREEZE):
        raise ValueError("Mismatched freeze")
    for f in [FREEZE, HOLDOUT, *RUN.glob("*.csv")]:
        if (OUTPUT / f.name).read_bytes() != f.read_bytes():
            raise ValueError(f"Different table or identifier {f.name}")
    with tempfile.TemporaryDirectory() as temp:
        p = Path(temp)
        with ZipFile(p / ARCHIVE.name, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
            files = [HACKATHON_DIR / "y3.ipynb", REPO_ROOT / "atomfab/pyproject.toml",
                     REPO_ROOT / "research/valency.py", REPO_ROOT / "research/README.md",
                     REPO_ROOT / "research/queries.json", REPO_ROOT / "research/trace.json",
                     REPO_ROOT / "results/experiment2/PROTOCOL.md"]
            for name in ("y_lab", "experiment2", "experiment3"):
                files.extend((HACKATHON_DIR / name).glob("*.py"))
            files.append(HACKATHON_DIR / "y_lab/config.json")
            for folder in (OUTPUT, REPO_ROOT / "research/experiment3"):
                files.extend(f for f in folder.iterdir() if f.suffix in (".md", ".json", ".csv", ".png"))
            for f in sorted(files):
                z.write(f, f.relative_to(REPO_ROOT))
            for f in sorted(MODELS.rglob("*.json")):
                z.write(f, f.relative_to(RUN))
            z.writestr("START_HERE.md", "# Experiment 3 · AtomFab challenge 3.18\n\n"
                       "Read [the findings](results/experiment3/README.md) first. "
                       "Open report.html for Y-risk. The main policy is the first learned fit (401). "
                       "The other four have reach- prefixes. Compare planner_two and planner. "
                       "The controls directory shows the first memory fit as policy, plus all "
                       "other memory, previous and economy fits. The y directory mirrors both "
                       "panels on standard Y. The planner_two reference repeats in each panel. "
                       "Use results/experiment3/final_summary.csv for the averages over fits.\n\n"
                       "Run python fabrication_policy.py in any report folder to replay its full panel "
                       "with the original AtomFab Gym installation. Keep the four folders together. "
                       "The notebook is atomfab/hackathon/y3.ipynb. See results/experiment3/PROTOCOL.md "
                       "and research/experiment3/README.md for the design and Valency queries.\n")
            for target in TARGETS:
                load_pair(target, "final", holdout["seed"])
                plan = make_evaluation_plan(target, episodes=EPISODES["final"][target])
                plan.save(p / "evaluation-plan.json")
                for panel in PANELS:
                    dst = location(target, panel)
                    data = read(RUN / "final" / target / f"{panel}.json")
                    write_json_atomic(p / "training.json", data["training"])
                    export_report(data, p)
                    for name in ("training.json", "evaluation-plan.json", "report.json", "report.html"):
                        z.write(p / name, dst / name)
                    z.write(SRC / "replay.py", dst / "fabrication_policy.py")
                    dev = RUN / "dev" / target / f"{panel}.json"
                    if sha256_file(dev) != frozen["development"][str(dev.relative_to(RUN))]:
                        raise ValueError("Changed development report")
                    z.write(dev, dev.relative_to(RUN))
        ARCHIVE.write_bytes((p / ARCHIVE.name).read_bytes())
    print(sha256_file(ARCHIVE), ARCHIVE.stat().st_size, "bytes", flush=True)


def verify():
    def replay(directory):
        env = {**os.environ, **WORKER_ENV_VARS}
        env.pop("PYTHONPATH", None)
        subprocess.run([sys.executable, "-B", "fabrication_policy.py"], cwd=directory,
                       env=env, check=True)

    with tempfile.TemporaryDirectory() as temp, ZipFile(ARCHIVE) as z:
        if len(set(z.namelist())) != len(z.namelist()) or z.testzip() is not None:
            raise ValueError("Invalid archive")
        z.extractall(temp)
        jobs = [Path(temp) / location(t, p) for t in TARGETS for p in PANELS]
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(replay, jobs))
    print("Verified archive", sha256_file(ARCHIVE), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "verify"])
    (build if parser.parse_args().command == "build" else verify)()
