"""Collect paired off-policy learning buffers only from the public hybrid API."""
import time
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import numpy as np
from atomfab_gym import FabricationEnv, RunSettings
from atomfab_gym.agents.reference import baseline
from experiment5.compat import prepare_md
from .design import OUT, SEEDS, design, training, sha, now, write

STEPS = 8192
KEYS = ("si_at_site", "atom_at_site", "target_si", "budget", "action_mask")


def train_agent(envs, seed, steps):
    """Use a fixed exploratory behavior policy, recording actual transitions."""
    chooser, actions, starts = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    planner, greedy = baseline("planner"), baseline("greedy")
    rows = []
    done = True
    tic = time.perf_counter()
    for i in range(steps):
        if done:
            index = int(chooser.integers(len(envs)))
            env = envs[index]
            root = int(starts.integers(2**63))
            obs, info = env.reset(seed=root)
            assert info["backend"] == "hybrid"
        u = actions.random()
        if u < .22:
            a = int(actions.choice(np.flatnonzero(obs["action_mask"])))
        else:
            a = (planner if u < .72 else greedy)(obs)
            if actions.random() < .72:
                a -= a % 3
                a += int(actions.integers(min(3, obs["budget"][1])))
        assert obs["action_mask"][a]
        after, _, end, truncated, info = env.step(a)
        assert np.array_equal(after["target_si"], obs["target_si"])
        done = end or truncated
        rows.append(dict(index=index, root=root, action=a, done=done, event=info["event"],
                         success=info["success"], damage=info["damage"], dose=info["step_exposure"],
                         delta=info["distance_delta"], relaxation_fs=info["relaxation_fs"],
                         **{k: obs[k] for k in KEYS}, **{"next_"+k: after[k] for k in KEYS}))
        obs = after
    data = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    data.update({k: obs[k] for k in ("neighbors", "protected", "site_rates")})
    return data, time.perf_counter() - tic


def collect(seed):
    path = OUT / "buffers" / f"{seed}.npz"
    if path.exists():
        raise FileExistsError(path)
    prepare_md()
    # Share a sampler for designs at the same displacement.
    with ExitStack() as stack:
        chosen = [None]
        def sample(rng):
            return chosen[0]
        goals = [(design(f"train-{i}", t), d) for i,(t,d) in enumerate(training())]
        envs = {d: stack.enter_context(FabricationEnv(goals[0][0], RunSettings(d,18,32),
                      targets=sample, si_slots=6, backend="hybrid")) for d in (2,3,4)}
        class Pool:
            def __len__(self):
                return len(goals)
            def __getitem__(self, index):
                chosen[0], d = goals[index]
                return envs[d]
        data, seconds = train_agent(Pool(), seed, STEPS)
    np.savez_compressed(path, **data)
    record = dict(seed=seed, seconds=seconds, steps=STEPS, targets=len(set(data["index"])),
                  episodes=int(data["done"].sum()), success=int(data["success"].sum()),
                  sha256=sha(path), finished=now())
    print(record, flush=True)
    write(path.with_suffix(".json"), record)


if __name__ == "__main__":
    path = OUT / "buffers"
    path.mkdir(parents=True, exist_ok=True)
    assert sha(OUT.parents[1] / "atomfab/hackathon/experiment7/design.py") == json.loads(
        (OUT / "split.json").read_text())["design_sha256"]
    write(path / "start.json", dict(started=now(), protocol=sha(OUT/"PROTOCOL.md"),
                                    split=sha(OUT/"split.json"), code=sha(__import__("pathlib").Path(__file__))))
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(collect, SEEDS))
