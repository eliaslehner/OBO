"""Check the Bellman objective, both start distributions and the original task."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

from .bounds import certificate, optimistic_score
from .policy import CASES, DamageGraph, declaration, environment, graph, reset_mass
from experiment3.policy import Graph
from experiment4.environment import plan
from experiment5.develop import exact_law, start_mass


class PolicyTests(TestCase):
    def test_only_the_placement_changes(self):
        baseline = declaration("original")
        self.assertEqual(baseline, plan(baseline.episodes))
        for case, center in zip(CASES, (12, 11), strict=True):
            current = declaration(case)
            self.assertEqual(replace(current, structure=baseline.structure), baseline)
            with environment(current) as env:
                target = {center, *env.lattice.neighbors[center]}
                self.assertEqual(set(current.structure.target), target)
                self.assertEqual(current.structure.sensitive, (4, 11))
                self.assertEqual(current.structure.protected, (6,))
        with self.assertRaises(ValueError):
            declaration("other")

    def test_reset_support(self):
        for case in CASES:
            g = graph(case)
            declared = declaration(case)
            mass = reset_mass(g, declared)
            if case == "original":
                np.testing.assert_array_equal(mass, start_mass(g))
            self.assertAlmostEqual(mass.sum(), 1.)
            self.assertTrue(np.all(mass >= 0))
            with environment(declared) as env:
                for seed in range(100):
                    obs, _ = env.reset(seed=seed)
                    sites = tuple(np.flatnonzero(obs["si_at_site"]))
                    self.assertGreater(mass[g.index[sites]], 0.)

    def test_single_remaining_command(self):
        with environment(declaration("centered")) as env:
            obs = env.reset(seed=17)[0]
        obs["budget"] = np.array([1, 1])
        g = DamageGraph(obs)
        law = exact_law(g, 1.)
        hit, slip, damage, _ = law[g.edge_class, 0].T
        # A miss cannot complete in one command. Either alternate can land on goal.
        score = hit * (g.after == g.goal) - damage
        for alt in (g.alt1, g.alt2):
            score += slip * .5 * (alt == g.goal)
        expected = np.maximum.reduceat(score, g.first)
        expected[g.goal] = 1.
        np.testing.assert_allclose(g.solve(law)[1], expected, atol=1e-14)
        original = Graph(obs).solve(law)
        for a, b in zip(original, g.priced(0.).solve(law), strict=True):
            np.testing.assert_array_equal(a, b)
        for bad in (float("nan"), -1, float("inf")):
            with self.assertRaises(ValueError):
                g.priced(bad)

    def test_original_certificate_and_relaxation(self):
        g = graph("original")
        starts = reset_mass(g, declaration("original"))
        law = exact_law(g, 1.)
        no_charge = certificate(g, law, starts, 0.)
        self.assertAlmostEqual(no_charge["score"], .8150284813620939)
        tight = certificate(g, law, starts, 31.07421875)
        self.assertLess(tight["damage_pct"], 10.)
        self.assertLess(tight["upper_at_10_pct"], 62.76)
        self.assertLess(tight["upper_at_10_pct"] - tight["completion_pct"], .003)
        relaxed = optimistic_score(g, law, starts) + .45
        self.assertGreater(relaxed, tight["upper_at_10_pct"] / 100)
        self.assertLess(relaxed, .75)
