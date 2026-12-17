"""Replay the C1 graph policy and three stock controllers with AtomFab Gym 0.6.3."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
from atomfab_gym import FabricationEnv, StructureDesign
from atomfab_gym.agents.reference import baseline
from atomfab_gym.evaluation.policy import EvaluationPlan, _episode, summarize
from policy import Policy

HERE = Path(__file__).resolve().parent
BASELINES = ("random", "greedy", "dose_aware")
TIMINGS = ("inference_s", "simulator_s", "episode_s")


def reward(success, distance_delta, damage, exposure):
    """Combined training reward. Gym reports distance after the action minus before."""
    return float(success) - 0.2 * distance_delta - float(damage) - 0.015 * exposure


def _read(name):
    return json.loads((HERE / name).read_bytes())


def load_policy():
    """Load the single predeclared demonstration checkpoint."""
    training = _read("training.json")
    path = HERE / "combined-7103-2048.npz"
    if sha256(path.read_bytes()).hexdigest() != training["checkpoint_sha256"]:
        raise ValueError("Checkpoint mismatch")
    return Policy.load(path)


def load_report():
    return _read("report.json")


def _seeds(root, count):
    return [int(s.generate_state(1, dtype=np.uint64)[0])
            for s in np.random.SeedSequence(root).spawn(count)]


def _environment(plan):
    # On Windows, defer an unrelated JAX MD model that requires Triton.
    if sys.platform == "win32" and "jax_md" not in sys.modules:
        from importlib import util
        from importlib.machinery import PathFinder

        class DeferUMA:
            @staticmethod
            def find_spec(fullname, path, target=None):
                if fullname == "jax_md._nn.uma":
                    spec = PathFinder.find_spec(fullname, path)
                    if spec:
                        spec.loader = util.LazyLoader(spec.loader)
                        return spec

        sys.meta_path.insert(0, DeferUMA)
        try:
            from jax_md import simulate  # noqa: F401
        finally:
            sys.meta_path.remove(DeferUMA)
    return FabricationEnv(plan.structure, plan.settings, si_slots=plan.si_slots, backend=plan.backend)


def _run(env, plan, agent, index, seed):
    controllers = {"policy": agent, **{name: baseline(name, seed=index) for name in BASELINES}}
    return {name: _episode(env, plan, controller, seed) for name, controller in controllers.items()}


def replay(episode=1):
    """Run one paired scenario. Episode numbering starts at one, as in report.html."""
    plan = EvaluationPlan.load(HERE / "evaluation-plan.json")
    if not 1 <= episode <= plan.episodes:
        raise ValueError(f"Choose an episode from 1 to {plan.episodes}")
    seed = _seeds(_read("training.json")["evaluation_seed"], episode)[-1]
    with _environment(plan) as env:
        return _run(env, plan, load_policy(), episode - 1, seed)


def verify(all_rows=False):
    plan = EvaluationPlan.load(HERE / "evaluation-plan.json")
    report = load_report()
    training = _read("training.json")
    if (plan.digest != report["declaration_sha256"] or plan.digest != training["evaluation_digest"]
            or plan.structure != StructureDesign.load(HERE / "target.json")
            or training != report["training"] or training["evaluation_seed"] != report["evaluation_seed"]
            or plan.backend != "hybrid" or plan.episodes != training["evaluation_episodes"]):
        raise ValueError("Inconsistent target, training record or evaluation plan")
    seeds = _seeds(report["evaluation_seed"], plan.episodes)
    runs = report["runs"]
    for name in ("policy", *BASELINES):
        rows = runs[name]
        if ([r["episode_seed"] for r in rows] != seeds or summarize(rows) != report["summaries"][name]
                or any(r["initial"] != runs["policy"][i]["initial"] for i, r in enumerate(rows))):
            raise ValueError(f"Invalid paired records for {name}")
    print(f"Checked {len(seeds):,} paired scenarios across four controllers.")
    agent = load_policy()
    count = plan.episodes if all_rows else 5
    with _environment(plan) as env:
        for i, seed in enumerate(seeds[:count]):
            for name, row in _run(env, plan, agent, i, seed).items():
                # The original evaluation shared identical paths. Wall times are not comparable.
                for key in TIMINGS:
                    row["metrics"][key] = None
                if row != runs[name][i]:
                    raise ValueError(f"Trajectory mismatch for {name} in episode {i+1}")
    print(f"Matched {4*count:,} live hybrid trajectories, including every recorded command.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Replay all 4,000 scenarios instead of the first five")
    verify(parser.parse_args().all)
