"""Charge terminal damage in the Bellman recursion, using the existing legal actions."""
from collections import defaultdict
from copy import copy
from dataclasses import replace

import numpy as np

from experiment5.design import archived
from experiment5.solver import Table
from experiment3.policy import Graph
from atomfab_gym import FabricationEnv
from atomfab_gym.environments.lattice import matching_distance
from atomfab_gym.evaluation.policy import EvaluationPlan
from y_lab.contract import build_design, build_settings, planner_two

CASES = ("original", "centered")
LABELS = ("risk", "completion", "planner_two")
N = 4000


def declaration(case, backend="fast"):
    design = build_design("y-risk")
    if case == "centered":
        design = replace(design, name="Y with sensitive center", target=(10, 11, 12, 20))
    elif case != "original":
        raise ValueError(f"Unknown placement {case}")
    return EvaluationPlan(design, build_settings(), episodes=N, backend=backend)


def environment(plan):
    return FabricationEnv(plan.structure, plan.settings, backend=plan.backend)


class DamageGraph(Graph):
    """Success is worth 1, exhaustion 0 and damage -penalty, paid once."""

    def priced(self, penalty):
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError("Invalid damage penalty")
        result = copy(self)
        result.penalty = penalty
        return result

    penalty = 1.

    def probabilities(self, law, dose):
        continuation = super().probabilities(law, dose)
        return continuation, self.penalty * law[self.edge_class, dose - 1, 2]

    def backups(self, values, probabilities):
        continuation, charge = probabilities
        return super().backups(values, continuation) - charge


def graph(case):
    with environment(declaration(case)) as env:
        return DamageGraph(env.reset(seed=17)[0])


def controllers(g):
    """Pool the five archived estimates before planning. No test observations."""
    law = np.mean([p for _, p in archived(g)], axis=0)
    def agent(penalty):
        model = g.priced(penalty)
        table, _ = model.solve(law)
        return Table(model, table)

    return dict(risk=agent(1.), completion=agent(0.), planner_two=planner_two)


def reset_mass(g, plan):
    """Uniform first admissible outward move, as in Gym's shuffled reset search."""
    with environment(plan) as env:
        editable = [int(i) for i in env.lattice.ids if i not in plan.structure.protected]
        costs = env.lattice.target_distances(editable, plan.structure.target)
    frontier = {g.goal: 1.}
    ends = np.append(g.first[1:], len(g.after))
    for depth in range(1, plan.settings.displacement + 1):
        following = defaultdict(float)
        for state, p in frontier.items():
            moves = [j for j in g.after[g.first[state]:ends[state]]
                     if matching_distance(costs, g.sites[j]) == depth]
            if not moves:
                raise ValueError("Backtracking would change the reset probabilities")
            for dest in moves:
                following[dest] += p / len(moves)
        frontier = following
    mass = np.zeros(len(g.sites))
    for state, p in frontier.items():
        mass[state] = p
    np.testing.assert_allclose(mass.sum(), 1., rtol=0, atol=1e-12)
    return mass
