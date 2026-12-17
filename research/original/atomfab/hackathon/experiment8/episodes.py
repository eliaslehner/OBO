"""Shared environment and rollouts. No changes to Gym dynamics."""
from functools import lru_cache
import math
import gymnasium as gym
import numpy as np
from experiment5.compat import prepare_md

prepare_md()

from atomfab_gym.environments.tasks import make_benchmark_env, choose_action, FabricationGoal, CompactBeamActions
from atomfab_gym.environments.compact_tasks import layouts, configuration
from atomfab_gym.physics.literature_rates import event_sections
from .policy import distance, features, occupancy, target, geometry


@lru_cache(maxsize=24)
def environment(task, variant, scenario, split, kev, budget):
    prepare_md()
    if budget == "fixed" or kev == 60:
        return make_benchmark_env(task, split=split, variant=variant, interaction_scenario=scenario)
    row = layouts()[task][split][variant].copy()
    factor = event_sections(60)[0] / event_sections(kev)[0]
    for key in ("episode_steps", "exposure_budget"):
        row[key] = math.ceil(row[key] * factor)
    cfg = configuration(task, row, scenario, "compact", False, True, None, None, 1)
    goal = FabricationGoal(name=task, si_sites=tuple(row["target"]), protected_sites=tuple(row["protected"]))
    base = gym.make("atomfab_gym/AtomicFabrication-v0", config=cfg, goals=goal)
    return CompactBeamActions(base, si_slots=len(row["initial"]), angle_index=0)


def baseline(env, method, rng, mask):
    if method in ("random", "dose_aware"):
        return choose_action(env, method, rng)
    greedy = choose_action(env, "greedy", rng)
    level = {"greedy_1s": 0, "greedy_5s": 1, "greedy": 2}[method]
    return next(greedy + j for j in range(level, -1, -1) if mask[greedy + j])


def step_record(obs, action, ledger, sites, d):
    src = sorted(occupancy(obs), key=obs["atom_at_site"].__getitem__)[action // 9]
    dest = int(obs["neighbors"][src, action // 3 % 3])
    hazards = {str(i): ledger["carbon_classes"][int(atom)]
               for i, atom in enumerate(obs["atom_at_site"]) if atom in ledger["carbon_classes"]}
    events = [[e["from_site"], e["to_site"], e["type"], e["realized"]] for e in ledger["events"]]
    vacancy = next((e[1] for e in events if e[2] == "modeled knock-on"), None)
    back = sum(1 for a, b in zip(events, events[1:]) if a[3] and b[3] and a[:2] == b[1::-1])
    return dict(action=int(action), src=src, dest=dest, dwell_s=ledger["delivered_s"],
                requested_s=ledger["requested_s"], electrons=ledger["incident_electrons"],
                si=list(sites), distance=d, backjump=back, hazards=hazards, vacancy=vacancy, events=events)


def episode(task, variant, scenario, seed, method, *, split, kev=60, budget="fixed", model=None,
            prior="conservative", replay=None, trace=False, panel="primary", index=0, fit=0):
    env = environment(task, variant, scenario, split, kev, budget)
    obs, info = env.reset(seed=seed, options={"beam_keV": float(kev)})
    limits = obs["budget"][:2].copy()
    n = len(obs["si_at_site"])
    if not np.array_equal(geometry(n).neighbors, obs["neighbors"]):
        raise ValueError("Unexpected layout")
    initial, goal = occupancy(obs), target(obs)
    protected = np.flatnonzero(obs["protected"]).tolist()
    d = distance(n, initial, goal)
    rng = np.random.default_rng([seed, 88])
    steps, total, electrons, seconds = [], 0., 0., 0.
    k = 0
    pending = None
    while True:
        mask = info["model_applicability_mask"]
        if method in ("phys_rl", "ctmc_planner", "oracle_ctmc", "collect"):
            ids, x, score = features(obs, mask, limits, kev, scenario if method == "oracle_ctmc" else prior)
            if method == "collect":
                if pending is not None:
                    replay.append((*pending, x))
                j = int(score.argmax())
                if rng.random() < .24:
                    j = int(rng.integers(len(ids)))
                elif rng.random() < .55:
                    j = int(rng.choice(np.flatnonzero(ids // 3 == ids[j] // 3)))
            else:
                j = int((model(x) if method == "phys_rl" else score).argmax())
            action = int(ids[j])
        else:
            action = baseline(env, method, rng, mask)
        if not mask[action]:
            raise ValueError("Illegal action")
        old = obs
        obs, _, terminated, truncated, info = env.step(action)
        log = info["selected_action"]["literature"]
        sites = occupancy(obs)
        after = distance(n, sites, goal)
        seconds += log["delivered_s"]
        electrons += log["incident_electrons"]
        complete = int(info["termination_reason"] == "goal complete")
        damage = int(log["modeled_knock_on"])
        reward = complete - damage + .2 * (d - after) - .001 * log["delivered_s"]
        total += reward
        if replay is not None:
            pending = (x[j], reward, .998 ** log["delivered_s"])
        if trace:
            steps.append(step_record(old, action, log, sites, d))
        d = after
        k += 1
        if terminated or truncated:
            if replay is not None:
                replay.append((*pending[:2], 0., None))
            break
    if not trace:
        return total, k, complete, damage, seconds
    trial = dict(panel=panel, task=task, variant=variant, scenario=scenario, kev=kev, budget=budget,
                 index=index, seed=seed, method=method, fit=fit, complete=complete, damage=damage,
                 dwell_s=seconds, electrons=electrons, steps=k, termination=info["termination_reason"], distance=d)
    return dict(trial=trial, xy=geometry(n).positions[:, :2].round(5).tolist(), initial=list(initial),
                target=list(goal), protected=protected, steps=steps)
