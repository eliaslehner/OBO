"""Reuse the frozen solver, replacing just the assumed slip mass and exposure price."""
from copy import copy

import numpy as np

from experiment3.policy import Controller, Graph


def shifted(prior, factor):
    if not 0 <= factor <= 1:
        raise ValueError("Invalid assumed slip multiplier")
    law = prior.copy()
    law[..., 3] += (1 - factor) * prior[..., 1]
    law[..., 1] *= factor
    return law


class PricedGraph(Graph):
    price = 0.

    def probabilities(self, law, dose):
        return super().probabilities(law, dose), self.price * dose

    def backups(self, values, probabilities):
        transition, charge = probabilities
        return super().backups(values, transition) - charge


class Policy(Controller):
    """The constructor gets an estimated, fixed or oracle factor. No env access."""

    def __init__(self, graph, factor, price):
        if not isinstance(graph, PricedGraph) or not np.isfinite(price) or price < 0:
            raise ValueError("Expected a priced graph and a nonnegative finite price")
        self.graph = copy(graph)  # Share immutable edges, isolate price and law.
        self.graph.price = price
        self.law = shifted(graph.prior, factor)
        self.table, self.initial_values = self.graph.solve(self.law)
