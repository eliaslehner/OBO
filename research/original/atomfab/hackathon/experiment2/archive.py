"""Build the portable second experiment and verify the extracted replay scripts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from atomfab_gym.evaluation.policy import export_report
from y_lab.contract import (HACKATHON_DIR, REPO_ROOT, WORKER_ENV_VARS,
                            make_evaluation_plan, sha256_file)
from .evaluate import COUNTS, FREEZE, UNLOCK, hashes, sources, validate
from .fit import JOBS, RESULTS, RUN, folder, read

DEST = RESULTS / "experiment2"
ARCHIVE = DEST / "fabrication.zip"


def location(target, seed):
    if target == "y-risk":
        return Path(".") if seed == 101 else Path(f"seed-{seed}")
    return Path("y") / f"seed-{seed}"


def build():
    frozen, holdout = read(FREEZE), read(UNLOCK)
    if (frozen["checkpoints"] != hashes() or frozen["sources"] != sources()
            or holdout["freeze_sha256"] != sha256_file(FREEZE)):
        raise ValueError("Frozen experiment has changed")
    for path in [FREEZE, UNLOCK, *RUN.glob("*.csv")]:
        if path.read_bytes() != (DEST / path.name).read_bytes():
            raise ValueError(f"{path.name} differs from the published table")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        output = tmp / ARCHIVE.name
        with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
            for package in ("y_lab", "experiment2"):
                for src in sorted((HACKATHON_DIR / package).iterdir()):
                    if src.suffix in (".py", ".json"):
                        z.write(src, src.relative_to(REPO_ROOT))
            for src in (HACKATHON_DIR / "y2.ipynb", HACKATHON_DIR / "REPORT.md",
                        REPO_ROOT / "atomfab/pyproject.toml", RESULTS / "selection.json"):
                z.write(src, src.relative_to(REPO_ROOT))
            for directory in (REPO_ROOT / "research", DEST):
                for src in sorted(directory.iterdir()):
                    if src.suffix in (".md", ".py", ".json", ".csv", ".png"):
                        z.write(src, src.relative_to(REPO_ROOT))
            z.writestr("START_HERE.md", "# Experiment 2\n\n"
                       "Open [the viewer](report.html) for Y-risk, training seed 101. "
                       "The selected agent is labeled policy. "
                       "See [the report](results/experiment2/README.md) for all six runs and "
                       "[the Valency research](research/README.md) for the paper trail. "
                       "With the AtomFab environment active, run "
                       "`python fabrication_policy.py` next to any report. "
                       "Keep the whole extracted folder together.\n")
            for target, seed in JOBS:
                src = folder(target, seed)
                dest = location(target, seed)
                report = read(src / "final.json")
                validate(report, target)
                if report["arm"] != frozen["selected"] or report["evaluation_seed"] != holdout["seed"]:
                    raise ValueError(f"Unmatched holdout {src}")
                plan = make_evaluation_plan(target, episodes=COUNTS["final"])
                if plan.digest != report["declaration_sha256"]:
                    raise ValueError("Changed evaluation plan")
                plan.save(tmp / "evaluation-plan.json")
                export_report(report, tmp)
                for name in ("evaluation-plan.json", "report.json", "report.html"):
                    z.write(tmp / name, dest / name)
                for name in ("features.json", "router.json", "training.json"):
                    z.write(src / name, dest / name)
                z.write(Path(__file__).with_name("replay.py"), dest / "fabrication_policy.py")
                z.write(src / "dev.json", Path("development") / target / str(seed) / "report.json")
        ARCHIVE.write_bytes(output.read_bytes())
    print(sha256_file(ARCHIVE), ARCHIVE.name, ARCHIVE.stat().st_size, "bytes", flush=True)


def verify(archive=ARCHIVE):
    """Run up to two clean Python processes on the extracted copy, outside the repo."""
    def check(folder):
        env = {**os.environ, **WORKER_ENV_VARS}
        env.pop("PYTHONPATH", None)
        result = subprocess.run([sys.executable, "-B", "fabrication_policy.py"], cwd=folder,
                                env=env, text=True, stdout=subprocess.PIPE, check=True)
        print(result.stdout.strip(), flush=True)

    with tempfile.TemporaryDirectory() as tmp, ZipFile(archive) as z:
        if len(set(z.namelist())) != len(z.namelist()) or z.testzip() is not None:
            raise ValueError("Invalid archive")
        z.extractall(tmp)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(check, [Path(tmp) / location(t, s) for t, s in JOBS]))
    print("Verified archive", sha256_file(archive), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "verify"])
    if parser.parse_args().command == "build":
        build()
    else:
        verify()
