"""Standalone entry point installed as fabrication_policy.py beside each report."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "atomfab/hackathon/experiment2").is_dir())
sys.path.insert(0, str(ROOT / "atomfab/hackathon"))

from atomfab_gym.evaluation.policy import EvaluationPlan
from experiment2.evaluate import read, run_evaluation, validate
from experiment2.policy import load_policies
from y_lab.contract import sha256_file, y_lab_code_hash


def load_policy(directory=HERE):
    """Return a callable that consumes a public AtomFab observation."""
    selected = read(ROOT / "results/experiment2/freeze.json")["selected"]
    return load_policies(directory)[selected]


def verify(directory=HERE):
    directory = Path(directory)
    analysis = ROOT / "results/experiment2"
    frozen = read(analysis / "freeze.json")
    holdout = read(analysis / "holdout.json")
    if sha256_file(analysis / "freeze.json") != holdout["freeze_sha256"]:
        raise ValueError("Invalid freeze")
    if y_lab_code_hash() != frozen["sources"]["y_lab"]:
        raise ValueError("Changed lab sources")
    for filename in ("fit.py", "policy.py", "evaluate.py"):
        if sha256_file(ROOT / "atomfab/hackathon/experiment2" / filename) != frozen["sources"][filename]:
            raise ValueError(f"Changed source {filename}")
    training = read(directory / "training.json")
    target, seed = training["target"], training["seed"]
    for filename in ("router.json", "features.json", "training.json"):
        if sha256_file(directory / filename) != frozen["checkpoints"][f"{target}/{seed}/{filename}"]:
            raise ValueError(f"Changed input {filename}")
    plan = EvaluationPlan.load(directory / "evaluation-plan.json")
    saved = read(directory / "report.json")
    if (saved["evaluation_seed"] != holdout["seed"] or saved["arm"] != frozen["selected"] or
            saved["declaration_sha256"] != plan.digest or saved["training"] != training):
        raise ValueError("The report does not match the frozen evaluation")
    starts = validate(saved, target)
    actual = run_evaluation(directory, plan, holdout["seed"], saved["arm"])
    validate(actual, target, starts)
    if saved["diagnostics"] != actual["diagnostics"]:
        raise ValueError("Policy diagnostics changed")
    for name, episodes in actual["runs"].items():
        for i, (new, old) in enumerate(zip(episodes, saved["runs"][name], strict=True), 1):
            # Wall times vary. All other fields, including frames, must match.
            for row in (new, old):
                for key in ("inference_s", "simulator_s", "episode_s"):
                    row["metrics"].pop(key)
            if new != old:
                raise ValueError(f"{target}/{seed}/{name} episode {i} changed")
    count = plan.episodes * len(actual["runs"])
    print(f"Verified {count} trajectories for {target}, training seed {seed}", flush=True)
    return count


if __name__ == "__main__":
    verify()
