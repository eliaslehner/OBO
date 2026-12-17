"""Exploratory model calculation on development starts. Never run or change the simulator law."""
from functools import lru_cache

import numpy as np

from atomfab_gym import decode_action
from y_lab.contract import make_env, planner_two
from .analysis import save
from .design import MODELS, RUN, SEEDS, read
from .policy import Controller, Graph

FACTORS = np.array([0., .5, 1.])


def reference_decision(obs, slots, cap):
    """Reconstruct only the public fields used by planner_two, keeping physical slot order."""
    current = np.zeros_like(obs["si_at_site"])
    occupied = list(slots)
    current[occupied] = 1
    identities = np.empty_like(obs["atom_at_site"])
    identities[occupied] = np.arange(len(occupied))
    identities[current == 0] = np.arange(len(occupied), len(current))
    blocked = current | obs["protected"]
    legal = blocked[obs["neighbors"][occupied]] == 0
    mask = legal[:, :, None] & (np.arange(1, 4) <= cap)
    view = dict(obs, si_at_site=current, atom_at_site=identities,
                action_mask=mask.ravel(), budget=np.array([1, cap]))
    return planner_two(view)


def expected(obs, graph, starts, controller=None):
    """Integrate over intended swaps, misses and alternate landings, with damage worth zero."""
    goal = frozenset(graph.target)
    neighbors = obs["neighbors"].tolist()
    protected = set(np.flatnonzero(obs["protected"]))
    rates = obs["site_rates"].astype(float)
    rates /= rates.sum(axis=-1, keepdims=True)

    @lru_cache(None)
    def planned(slots, cap):
        return reference_decision(obs, slots, cap)

    @lru_cache(None)
    def value(slots, steps, units):
        missing = len(goal.difference(slots))
        if not missing:
            return np.ones(len(FACTORS))
        if missing > min(steps, units):
            return np.zeros(len(FACTORS))
        if controller is None:
            code = planned(slots, min(units, 3))
        else:
            code = int(controller.table[steps, units, graph.index[slots]])
        slot, direction, dose = decode_action(code)
        origin = slots[slot]
        focus = neighbors[origin][direction]
        others = set(neighbors[origin]).difference(slots, protected, {focus})
        hit, slip, _, miss = rates[focus, dose - 1]

        def advance(dest):
            state = slots[:slot] + (dest,) + slots[slot + 1:]
            if controller is not None:
                state = tuple(sorted(state))
            return value(state, steps - 1, units - dose)

        stay = advance(origin)
        alt = sum(map(advance, others)) / len(others) if others else stay
        return hit * advance(focus) + miss * stay + slip * (FACTORS * alt + (1 - FACTORS) * stay)

    scores = [value(tuple(sorted(s)) if controller is not None else s, *graph.limits) for s in starts]
    value.cache_clear()
    planned.cache_clear()
    return np.mean(scores, axis=0)


def calculate(report, root):
    rows = report["runs"]["planner_two"]
    with make_env("y-risk") as env:
        obs, _ = env.reset(seed=SEEDS[0])
    graph = Graph(obs)
    starts = [tuple(r["frames"][0]["sites_by_slot"]) for r in rows]
    for r in rows:
        for before, after in zip(r["frames"], r["frames"][1:]):
            cap = min(before["remaining_exposure"], 3)
            if reference_decision(obs, tuple(before["sites_by_slot"]), cap) != after["action"]:
                raise ValueError("Reconstructed planner decision changed")
    output = []
    for seed in (None, *SEEDS):
        solver = None if seed is None else Controller(graph, read(root / "y-risk" / f"{seed}.json"))
        scores = expected(obs, graph, starts, solver)
        if not np.all((0 <= scores) & (scores <= 1)):
            raise ValueError("Probability outside [0,1]")
        label = "planner_two" if seed is None else f"reach-{seed}"
        print(label, scores, flush=True)
        for factor, score in zip(FACTORS, scores, strict=True):
            output.append(dict(agent=label, slip_factor=factor, dev_scenarios=len(starts),
                               model_completion_pct=100 * score))
    return output


if __name__ == "__main__":
    save("sensitivity.csv", calculate(read(RUN / "dev/y-risk/reach.json"), MODELS))
