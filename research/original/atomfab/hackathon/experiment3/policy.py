"""Finite-horizon control from public site features and a fitted event law."""
from itertools import combinations

import numpy as np

from atomfab_gym import encode_action, silicon_sites
from y_lab.contract import assert_legal_action, planner_two
from .fit import classes, rates


class Graph:
    """All four-Si occupancies of the small editable graph. No simulator rollouts."""

    def __init__(self, obs):
        self.target = tuple(np.flatnonzero(obs["target_si"]))
        self.limits = tuple(map(int, obs["budget"]))
        self.prior, groups = classes(obs)
        editable = np.flatnonzero(~obs["protected"].astype(bool))
        if len(editable) > 24 or len(self.target) != 4:
            raise ValueError("This solver targets four Si on small graphs")
        self.sites = np.array(list(combinations(editable, len(self.target))), dtype=np.int32)
        self.index = {tuple(row): i for i, row in enumerate(self.sites.tolist())}
        self.goal = self.index[self.target]
        n = len(self.sites)
        self.signature = self.task(obs)

        # Each directed edge moves one Si to an editable, unoccupied neighbor.
        neighbors = obs["neighbors"][self.sites]
        occupied = np.zeros((n, len(obs["protected"])), dtype=bool)
        occupied[:, obs["protected"].astype(bool)] = True
        occupied[np.arange(n)[:, None], self.sites] = True
        legal = (neighbors >= 0) & ~occupied[np.arange(n)[:, None, None], neighbors]
        row, atom, direction = np.nonzero(legal)
        if len(np.unique(row)) != n:
            raise ValueError("Isolated configuration")
        focus = neighbors[row, atom, direction]
        moved = self.sites[row].copy()
        moved[np.arange(len(moved)), atom] = focus
        moved.sort(axis=1)
        after = np.array([self.index[tuple(x)] for x in moved.tolist()], dtype=np.int32)
        self.before = row.astype(np.int32)
        self.after = after
        self.edge_class = groups[focus]
        self.first = np.searchsorted(row, np.arange(n))
        self.base_command = (9 * atom + 3 * direction).astype(np.uint8)

        # Two equally weighted slots encode 0, 1 or 2 alternate legal landings.
        # With none, an unintended event leaves the state unchanged.
        lookup = np.full(legal.shape, -1, dtype=np.int32)
        lookup[row, atom, direction] = after
        x = lookup[row, atom, (direction + 1) % 3]
        y = lookup[row, atom, (direction + 2) % 3]
        self.alt1 = np.where(x >= 0, x, np.where(y >= 0, y, self.before))
        self.alt2 = np.where(y >= 0, y, self.alt1)

    @staticmethod
    def task(obs):
        return tuple(obs[k].tobytes() for k in ("neighbors", "protected", "target_si", "site_rates"))

    def probabilities(self, law, dose):
        intended, slip, damage, miss = law[self.edge_class, dose - 1].T
        return intended, slip * .5, miss

    def backups(self, values, probabilities):
        # A damaged sample terminates with zero value. No renormalization.
        intended, half_slip, miss = probabilities
        return (intended * values[self.after] + miss * values[self.before]
                + half_slip * (values[self.alt1] + values[self.alt2]))

    def solve(self, law, *, fixed=False, economy=False):
        """Backward induction, retaining only an action byte per reachable budget and state."""
        steps, exposure = self.limits
        n = len(self.sites)
        table = np.full((steps + 1, exposure + 1, n), 255, dtype=np.uint8)
        prior = np.zeros((exposure + 1, n))
        prior[:, self.goal] = 1.
        weights = {d: self.probabilities(law, d) for d in (1, 2, 3)}
        for t in range(1, steps + 1):
            current = np.zeros_like(prior)
            current[:, self.goal] = 1.
            # Only compute budgets reachable from the declared initial limits.
            spent_steps = steps - t
            for b in range(max(1, exposure - 3 * spent_steps), exposure - spent_steps + 1):
                best = np.full(n, -np.inf)
                actions = table[t, b]
                doses = (min(2, b),) if fixed else range(1, min(3, b) + 1)
                for dose in doses:
                    q = self.backups(prior[b - dose], weights[dose])
                    if economy:
                        q -= .002 + .004 * dose
                    maximum = np.maximum.reduceat(q, self.first)
                    win = maximum > best
                    # Exact ties favor lower dose, then lower site and direction.
                    commands = np.where(q == maximum[self.before], self.base_command, np.uint8(255))
                    within = np.minimum.reduceat(commands, self.first)
                    actions[win] = within[win] + dose - 1
                    best[win] = maximum[win]
                best[self.goal] = 1.
                current[b] = best
            prior = current
        return table, prior[exposure]


class Controller:
    def __init__(self, graph, model=None, *, fixed=False, economy=False):
        self.graph = graph
        law = graph.prior if model is None else rates(model, graph.prior)
        self.table, self.initial_values = graph.solve(law, fixed=fixed, economy=economy)

    def __call__(self, obs):
        if self.graph.task(obs) != self.graph.signature:
            raise ValueError("Task changed after compilation")
        state = self.graph.index[tuple(np.flatnonzero(obs["si_at_site"]))]
        steps, exposure = map(int, obs["budget"])
        code = int(self.table[steps, exposure, state])
        if code == 255 or state == self.graph.goal:
            raise ValueError("Unreachable budget or terminal state")
        # Table rows are sorted by site. Beam commands use persistent atom IDs.
        atom, pair = divmod(code, 9)
        direction, level = divmod(pair, 3)
        origin = int(self.graph.sites[state, atom])
        slot = silicon_sites(obs).index(origin)
        return assert_legal_action(obs, encode_action(slot, direction, level + 1))


class Rescue:
    """Return control to the previous learned policy after three planner actions."""

    def __init__(self, previous):
        self.previous = previous
        self.handoffs = self.planner_calls = 0
        self.reset()

    def reset(self):
        self.recent = ()
        self.remaining = 0

    def __call__(self, obs):
        state = tuple(np.flatnonzero(obs["si_at_site"]))
        if (not self.remaining and len(self.recent) == 2
                and self.recent[0] == state and self.recent[1] != state):
            self.remaining = 3
            self.handoffs += 1
        self.recent = (*self.recent[-1:], state)
        if self.remaining:
            self.remaining -= 1
            self.planner_calls += 1
            return planner_two(obs)
        return self.previous(obs)
