"""Cross-check the vectorized recurrence against direct short-horizon enumeration."""
from functools import lru_cache
import unittest
from unittest.mock import patch

import numpy as np

from atomfab_gym import FabricationEnv, decode_action, silicon_sites
from y_lab.contract import build_design, build_settings
from .fit import classes, posterior, rates
from .policy import Controller, Graph, Rescue


def brute(obs, *, fixed=False, economy=False):
    """Independent tiny oracle using sets, public probabilities and recursion."""
    goal = frozenset(np.flatnonzero(obs["target_si"]))
    blocked = frozenset(np.flatnonzero(obs["protected"]))
    law = obs["site_rates"].astype(float)
    law /= law.sum(axis=-1, keepdims=True)

    @lru_cache(None)
    def value(sites, actions, units):
        if sites == goal:
            return 1.
        if not actions or not units:
            return 0.
        best = -np.inf
        for source in sites:
            available = set(obs["neighbors"][source]) - blocked - sites
            for focus in available:
                for dose in ([min(units, 2)] if fixed else range(1, min(units, 3) + 1)):
                    hit, slip, _, miss = law[focus, dose - 1]
                    other = available - {focus}
                    def successor(dest):
                        return value(sites - {source} | {dest}, actions - 1, units - dose)
                    q = hit * successor(focus) + miss * successor(source)
                    q += slip * (sum(map(successor, other)) / len(other) if other else successor(source))
                    if economy:
                        q -= .002 + .004 * dose
                    best = max(q, best)
        return best

    return value


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with FabricationEnv(build_design("y-risk"), build_settings(), backend="fast") as env:
            cls.obs, _ = env.reset(seed=999)
        cls.obs["budget"] = np.array([2, 4], dtype=np.int32)
        cls.graph = Graph(cls.obs)

    def test_short_horizon(self):
        for options in ({}, {"fixed": True}, {"economy": True}):
            solver = Controller(self.graph, **options)
            value = brute(self.obs, **options)
            for sites in [(3, 10, 12, 13), (3, 10, 11, 13), (3, 11, 13, 14), (3, 11, 12, 13)]:
                self.assertAlmostEqual(value(frozenset(sites), 2, 4),
                                       solver.initial_values[self.graph.index[sites]], places=11)

    def test_identity_permutation_and_last_unit(self):
        o = self.obs.copy()
        o["budget"] = np.array([1, 1])
        o["si_at_site"] = np.zeros(24, dtype=np.int8)
        o["si_at_site"][[3, 10, 12, 13]] = 1
        o["atom_at_site"] = np.arange(24)[::-1]
        o["action_mask"] = np.zeros(36, dtype=np.int8)
        for slot, s in enumerate(silicon_sites(o)):
            for direction, dest in enumerate(o["neighbors"][s]):
                if not o["protected"][dest] and not o["si_at_site"][dest]:
                    o["action_mask"][9 * slot + 3 * direction] = 1
        slot, direction, dose = decode_action(Controller(self.graph)(o))
        self.assertEqual((silicon_sites(o)[slot], o["neighbors"][10, direction], dose), (10, 11, 1))

    def test_kernel_and_occupancies(self):
        g = self.graph
        self.assertEqual(len(g.sites), 8855)
        self.assertNotIn(6, g.sites)
        self.assertTrue(np.all(g.before != g.after))
        for d in (1, 2, 3):
            mass = g.backups(np.ones(len(g.sites)), g.probabilities(g.prior, d))
            np.testing.assert_allclose(mass, 1 - g.prior[g.edge_class, d - 1, 2])
        self.assertTrue(np.any((g.alt1 == g.before) & (g.alt2 == g.before)))
        self.assertTrue(np.any(g.alt1 != g.alt2))

    def test_prior_and_counts(self):
        law, groups = classes(self.obs)
        self.assertEqual(groups[4], groups[11])
        counts = np.zeros_like(law)
        np.testing.assert_allclose(law, posterior(law, counts))
        counts[0, 0, 1] = 16
        updated = posterior(law, counts)
        self.assertGreater(updated[0, 0, 1], law[0, 0, 1])
        np.testing.assert_allclose(updated.sum(axis=-1), 1)
        with self.assertRaises(ValueError):
            rates({"counts": counts, "format": "unknown"}, law)

    @patch("experiment3.policy.planner_two", return_value=2)
    def test_handoff_and_reset(self, planner):
        p = Rescue(lambda o: 1)
        def run(series):
            return [p({"si_at_site": np.array([i, 1-i])}) for i in series]
        self.assertEqual(run([1, 1, 1]), [1, 1, 1])
        self.assertEqual(run([0, 1, 1, 1, 1]), [1, 2, 2, 2, 1])
        self.assertEqual(run([0, 1]), [1, 2])
        p.reset()
        self.assertEqual(run([0, 0]), [1, 1])
        self.assertEqual((p.handoffs, planner.call_count), (2, 4))
