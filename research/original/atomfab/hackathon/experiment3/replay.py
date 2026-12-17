"""Installed beside an exported report as fabrication_policy.py."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "atomfab/hackathon/experiment3").is_dir())
sys.path.insert(0, str(ROOT / "atomfab/hackathon"))

import atomfab_gym
from atomfab_gym.evaluation.policy import EvaluationPlan
from experiment3.design import OUTPUT, SRC, read
from experiment3.panel import compile_panel, evaluate_panel, validate
from y_lab.contract import make_evaluation_plan, sha256_file, y_lab_code_hash


def load_policy(directory=HERE):
    """Compile the selected controller from the frozen counts and public graph."""
    meta = read(directory / "training.json")
    return compile_panel(ROOT / "models", meta["target"], meta["panel"])[meta["primary"]]


def check_inputs():
    frozen, holdout = read(OUTPUT / "freeze.json"), read(OUTPUT / "holdout.json")
    if sha256_file(OUTPUT / "freeze.json") != holdout["freeze_sha256"]:
        raise ValueError("Changed freeze")
    data = frozen["inputs"]
    for folder, entries in [(ROOT / "models", data["models"]), (SRC, data["code"])]:
        for name, digest in entries.items():
            if sha256_file(folder / name) != digest:
                raise ValueError(f"Changed input {name}")
    if (y_lab_code_hash() != data["y_lab"] or sha256_file(OUTPUT / "PROTOCOL.md") != data["protocol"]
            or sha256_file(SRC.parent / "experiment2/policy.py") != data["previous"]):
        raise ValueError("Changed protocol or lab sources")
    if y_lab_code_hash(Path(atomfab_gym.__file__).parent) != data["simulator"]:
        raise ValueError("Use the original installation of AtomFab Gym 0.6.3")
    return frozen, holdout


def verify(directory=HERE):
    frozen, holdout = check_inputs()
    plan = EvaluationPlan.load(directory / "evaluation-plan.json")
    saved = read(directory / "report.json")
    meta = read(directory / "training.json")
    target, panel = meta["target"], meta["panel"]
    n = frozen["episodes"]["final"][target]
    if plan.digest != make_evaluation_plan(target, episodes=n).digest or saved["training"] != meta:
        raise ValueError("Plan or training metadata changed")
    seed = holdout["seed"]
    validate(saved, plan, seed)
    actual = evaluate_panel(ROOT / "models", plan, target, panel, seed)
    validate(actual, plan, seed)
    if (actual["memory"] != saved["memory"] or actual["training"] != meta
            or actual["runs"].keys() != saved["runs"].keys()):
        raise ValueError("Policy list or handoff counts changed")
    for label, rows in actual["runs"].items():
        for i, (new, old) in enumerate(zip(rows, saved["runs"][label], strict=True), 1):
            for row in (new, old):
                for key in ("inference_s", "simulator_s", "episode_s"):
                    row["metrics"].pop(key)
            if new != old:
                raise ValueError(f"{target}/{panel}/{label} episode {i} changed")
    count = n * len(actual["runs"])
    print(f"Verified {count} trajectories for {target}/{panel}", flush=True)
    return count


if __name__ == "__main__":
    verify()
