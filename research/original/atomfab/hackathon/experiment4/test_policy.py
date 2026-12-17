"""Cross-check cost, terminal accounting, and shared paths on independent runs."""
from unittest import TestCase
import numpy as np

from atomfab_gym.agents.reference import baseline
from experiment3.policy import Graph
from y_lab.contract import planner_two
from .develop import expected, select
from .design import PRICES
from .environment import episode, make_env, plan
from .policy import Policy, PricedGraph, shifted
from .run import paired


class PolicyTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with make_env(1) as env:
            cls.obs = env.reset(seed=50121)[0]
        cls.obs["budget"] = np.array([3, 5])
        cls.graph = PricedGraph(cls.obs)

    def test_control_and_probability(self):
        base = Graph(self.obs)
        table, values = base.solve(base.prior)
        unpriced = Policy(self.graph, 1, 0)
        np.testing.assert_array_equal(unpriced.table, table)
        np.testing.assert_array_equal(unpriced.initial_values, values)
        half = shifted(base.prior, .5)
        np.testing.assert_allclose(half.sum(axis=-1), 1)
        np.testing.assert_allclose(half[..., 1], .5 * base.prior[..., 1])
        np.testing.assert_allclose(half[..., 3], base.prior[..., 3] + half[..., 1])
        with self.assertRaises(ValueError):
            Policy(self.graph, 2, .01)

    def test_forward_matches_backward(self):
        start = [self.graph.index[s] for s in [(3, 10, 12, 13), (3, 10, 12, 13), (3, 11, 12, 14)]]
        for rate in (0., .3, 1.):
            a = expected(Policy(self.graph, rate, 0.), start)
            b = expected(Policy(self.graph, rate, .03), start)
            self.assertLessEqual(b["exposure"], a["exposure"] + 1e-8)
            self.assertGreaterEqual(a["completion_pct"] + 1e-8, b["completion_pct"])

    def test_price_needs_both_constraints(self):
        rows = [dict(price=p, exposure=c) for p, costs in zip(
            PRICES, [(8, 8, 10), (9.5, 9.5, 9.5), (9, 9, 9.65)]) for c in costs]
        self.assertEqual(select(rows), dict(price=PRICES[2], feasible=True))

    def test_shared_paths_equal_separate_runs(self):
        policies = dict(two=planner_two, classic=baseline("planner"), again=planner_two,
                        greedy=baseline("greedy"))
        for backend in ("fast", "hybrid"):
            with make_env(.25, backend) as env:
                declaration = plan(4, backend)
                for seed in (11738, 52127, 21, 97):
                    groups = paired(env, declaration, policies, seed)
                    self.assertLess(len(groups), len(policies))
                    runs = {n: g["row"] for g in groups for n in g["labels"]}
                    for label, fn in policies.items():
                        self.assertEqual(runs[label], episode(env, declaration, fn, seed))
