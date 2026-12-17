"""Estimate a pooled event law per public rate class and exposure."""
from zipfile import ZipFile

import numpy as np

from atomfab_gym import encode_action, silicon_sites
from y_lab.contract import REPO_ROOT, assert_legal_action, make_env, sha256_file, write_json_atomic
from y_lab.rewards import sparse
from y_lab.run import SchedulerLock
from .design import CFG, LOCK, MODELS, OLD_SEEDS, RUN, SEEDS, SRC, TARGETS, parallel, read

PRIOR = 64
EVENTS = ("exchange", "unintended", "damage", "miss")


def classes(obs):
    """Match the observation's complete rate profiles, without naming any site."""
    law, index = np.unique(obs["site_rates"], axis=0, return_inverse=True)
    law = law.astype(float)
    return law / law.sum(axis=-1, keepdims=True), index.ravel()


def posterior(prior, counts):
    return (PRIOR * prior + counts) / (PRIOR + counts.sum(axis=-1, keepdims=True))


def explore(obs, groups, rng):
    """Balance reachable rate classes. Sample a legal direction, then the dose."""
    mask = obs["action_mask"].reshape(-1, 3, 3)
    slots, directions = np.nonzero(mask[:, :, 0])
    sites = np.array(silicon_sites(obs))
    foci = obs["neighbors"][sites[slots], directions]
    labels = groups[foci]
    label = int(rng.choice(np.unique(labels)))
    i = int(rng.choice(np.flatnonzero(labels == label)))
    slot, direction = int(slots[i]), int(directions[i])
    level = int(rng.choice(np.flatnonzero(mask[slot, direction])))
    multiple = bool(mask[slot, :, 0].sum() > 1)
    return encode_action(slot, direction, level + 1), label, level, multiple


def train_agent(env, seed, steps):
    """Offline model-based RL. Estimate transitions here, solve on the public graph."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    law, groups = classes(obs)
    counts = np.zeros_like(law, dtype=np.int64)
    skipped = episodes = swaps = successes = 0
    for _ in range(steps):
        action, group, level, multiple = explore(obs, groups, rng)
        obs, reward, terminated, truncated, info = env.step(assert_legal_action(obs, action))
        if (info["backend"] != "hybrid" or info["event"] not in EVENTS
                or info["protected_attempt"] or not info["action_legal"]):
            raise RuntimeError("Unexpected training outcome")
        if multiple:
            counts[group, level, EVENTS.index(info["event"])] += 1
        else:
            # With a single neighbor the environment reports a slip as a miss.
            skipped += 1
        swaps += int(info["relaxation_fs"] > 0)
        successes += int(reward)
        if terminated or truncated:
            episodes += 1
            obs, _ = env.reset()
    if counts.sum() + skipped != steps or not swaps or not counts.sum(axis=-1).all():
        raise ValueError("Insufficient hybrid data")
    return dict(format="atomfab-event-model-v1", seed=seed, steps=steps, backend="hybrid",
                episodes=episodes, successes=successes, md_swaps=swaps, excluded=skipped,
                events=list(EVENTS), prior_weight=PRIOR, prior=law.tolist(), counts=counts.tolist(),
                estimated=posterior(law, counts).tolist())


def rates(model, public):
    """Reject mismatched rate profiles, inconsistent estimates or incomplete counts."""
    counts = np.asarray(model["counts"])
    if (model["format"] != "atomfab-event-model-v1" or model["events"] != list(EVENTS)
            or not np.array_equal(public, model["prior"]) or model["prior_weight"] != PRIOR
            or counts.shape != public.shape or np.any(counts < 0)
            or counts.sum() + model["excluded"] != model["steps"]
            or not np.array_equal(posterior(public, counts), model["estimated"])):
        raise ValueError("Incompatible event model")
    return np.asarray(model["estimated"])


def fit(target, seed):
    with make_env(target, reward_fn=sparse) as env:
        model = train_agent(env, seed, CFG["train"]["steps"])
    model.update(target=target, fit_sha256=sha256_file(SRC / "fit.py"))
    path = write_json_atomic(MODELS / target / f"{seed}.json", model)
    rates(read(path), np.array(model["prior"]))
    return model["md_swaps"], model["excluded"]


def import_controls():
    old = REPO_ROOT / "results/experiment2"
    frozen = read(old / "freeze.json")
    if frozen["selected"] != "both":
        raise ValueError("Unexpected predecessor")
    with ZipFile(old / "fabrication.zip") as archive:
        for target in TARGETS:
            for seed in OLD_SEEDS:
                prefix = "y/" if target == "y" else ""
                if target == "y" or seed != OLD_SEEDS[0]:
                    prefix += f"seed-{seed}/"
                dest = MODELS / target / f"previous-{seed}"
                dest.mkdir(parents=True, exist_ok=True)
                for name in ("router.json", "features.json"):
                    path = dest / name
                    path.write_bytes(archive.read(prefix + name))
                    if sha256_file(path) != frozen["checkpoints"][f"{target}/{seed}/{name}"]:
                        raise ValueError("Changed experiment 2 control")


if __name__ == "__main__":
    with SchedulerLock(LOCK, purpose="experiment3-training"):
        if (RUN / "freeze.json").exists() or (RUN / "dev").exists():
            raise SystemExit("Training closed. Use a clean checkout for new fits.")
        import_controls()
        parallel(fit, [(t, s) for s in SEEDS for t in TARGETS])
