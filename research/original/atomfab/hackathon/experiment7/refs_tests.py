"""Numerical and provenance checks for the eight external controls."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from unittest import TestCase

import numpy as np

from experiment5.compat import prepare_md
from experiment5.develop import exact_law
from experiment6.policy import DamageGraph, reset_mass
from .design import env_for, plans
from .references import Graph, METHODS, OUTPUT, TABLES, _solver, _static, load_controllers
from .refs_bounds import _witness, forward


class ReferenceTests(TestCase):
    def test_graph_matches_archived_order(self):
        p = plans()["original"]
        g = Graph(p)
        old = DamageGraph(dict(**_static(p), budget=g.limits))
        for field in ("sites", "prior", "before", "after", "alt1", "alt2",
                      "first", "base_command", "edge_class"):
            np.testing.assert_array_equal(getattr(g, field), getattr(old, field))
        starts = reset_mass(g, p)
        self.assertEqual(np.count_nonzero(starts), 82)

    def test_one_step_joint_backup(self):
        for case in ("original", "trimer", "ring"):
            p = plans()[case]
            g = Graph(replace(p, settings=replace(p.settings, actions=1, exposure=1, displacement=1)))
            law = exact_law(g, 1.)
            hit, slip, damage, _ = law[g.edge_class, 0].T
            q = hit * (g.after == g.goal) - 1.25 * damage - .01
            for alternate in (g.alt1, g.alt2):
                q += .5 * slip * (alternate == g.goal)
            expected = np.maximum.reduceat(q, g.first)
            expected[g.goal] = 1.
            actual = _solver(g, False)(law, 1.25, .01)
            np.testing.assert_allclose(actual[1], expected, atol=1e-14)
            if os.environ.get("ATOMFAB_TEST_CUDA"):
                device = _solver(g, True)(law, 1.25, .01)
                for a, b in zip(actual, device, strict=True):
                    np.testing.assert_array_equal(a, b)

    def test_original_limits(self):
        plan = plans()["original"]
        g = Graph(plan)
        starts = reset_mass(g, plan)
        law = exact_law(g, 1.)
        for p, q, upper in ((0., 0., 81.502848), (31.07421875, 0., 62.757638), (0., .0161, 75.352258)):
            table, values = _solver(g, False)(law, p, q)
            stats = forward(g, table, law, starts)
            self.assertAlmostEqual(100 * (starts @ values + .1*p + 10*q), upper, places=5)
            score = (stats["completion_pct"] - p*stats["damage_pct"])/100 - q*stats["exposure"]
            self.assertAlmostEqual(starts @ values, score, places=11)

    def test_original_table_identity(self):
        frozen = json.loads((OUTPUT.parent.parent / "experiment6/freeze.json").read_text())
        manifest = json.loads((OUTPUT / "manifest.json").read_text())
        for case in ("original", "centered"):
            p = plans()[case]
            self.assertEqual(manifest["plans"][p.digest]["tables"]["exp6"], frozen["tables"][case]["risk"])
            g = Graph(p)
            table = _solver(g, False)(exact_law(g, 1.), 0., 0.)[0]
            self.assertEqual(sha256(table).hexdigest(), manifest["plans"][p.digest]["tables"]["dp"])

    def test_strict_damage_threshold(self):
        self.assertIsNone(_witness([dict(completion_pct=85., damage_pct=10., exposure=9.)]))
        self.assertIsNotNone(_witness([dict(completion_pct=85., damage_pct=9.9, exposure=10.)]))

    def test_reload_and_hybrid_observations(self):
        if not TABLES.is_dir():
            self.skipTest("Run python -m experiment7.references first to build ref cache")
        prepare_md()
        for case, p in plans().items():
            panel = load_controllers(p)
            self.assertEqual(tuple(panel), METHODS)
            with env_for(p) as env:
                obs = env.reset(seed=17)[0]
                for key, value in _static(p).items():
                    np.testing.assert_array_equal(obs[key], value)
                for name, controller in panel.items():
                    self.assertTrue(obs["action_mask"][controller(obs)], (case, name))
