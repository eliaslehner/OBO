"""Independent invariants for the switch, budgets, GPU path and sampling."""
import os
from unittest import TestCase

import numpy as np

from .analysis import intervals, paired_data, scenario_metrics
from .design import FACTORS, GRID, LABELS, N, PROBES, archived, calibrations
from .develop import exact_law, forward, select, start_mass
from .run import exclude, validate_draw
from .solver import Cuda, PricedGraph, Table, cpu, graph, switched
from experiment3.policy import Controller, Graph
from experiment4.analysis import Trial
from experiment4.environment import episode, make_env, plan
from experiment4.policy import Policy
from experiment4.run import paired
from y_lab.contract import planner_two


class ModelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = graph()
        cls.mass = start_mass(cls.g)
        with make_env(1) as env:
            cls.obs = env.reset(seed=71)[0]
        cls.obs["budget"] = np.array([3, 5])
        cls.small = PricedGraph(cls.obs)

    def test_graph_and_starts(self):
        self.assertEqual(self.mass.shape, (8855,))
        self.assertEqual(np.count_nonzero(self.mass), 82)
        self.assertAlmostEqual(self.mass.sum(), 1)
        with make_env(1) as env:
            for seed in range(100):
                obs = env.reset(seed=seed)[0]
                self.assertGreater(self.mass[self.g.index[tuple(np.flatnonzero(obs["si_at_site"]))]], 0)

    def test_frozen_sources(self):
        self.assertEqual(len(calibrations()), 25)
        self.assertEqual(len(list(archived(self.g))), 5)
        self.assertEqual(len(GRID), 61)
        self.assertEqual((min(GRID), max(GRID)), (0., .018))

    def test_switch_uses_current_state(self):
        g = self.small
        a = Policy(g, .77, 0.)
        b = Policy(g, .77, .018)
        table = switched(g, a.table, b.table)
        self.assertTrue(np.any(a.table != b.table))
        for occupied, source in ((True, b), (False, a)):
            mask = np.array([(11 in sites) == occupied for sites in g.sites])
            np.testing.assert_array_equal(table[..., mask], source.table[..., mask])
        np.testing.assert_array_equal(switched(g, a.table, a.table), a.table)
        other = Graph(self.obs)
        np.testing.assert_array_equal(Policy(g, 1, 0).table, Controller(other).table)

    def test_bound_and_forward(self):
        g = self.small
        for f in (0., .5, 1.):
            law = exact_law(g, f)
            plain, _ = cpu(g, law, 0.)
            table, values = cpu(g, law, .015)
            a = forward(g, table, law, self.mass)
            b = forward(g, switched(g, plain, table), law, self.mass)
            v = self.mass @ values
            self.assertAlmostEqual(a["completion_pct"]/100 - .015*a["exposure"], v)
            self.assertLessEqual(b["completion_pct"]/100, v + .015*b["exposure"] + 1e-12)

    def test_price_selection(self):
        def row(cost, success, price):
            return dict(price=price, exposure=cost, completion_pct=success)
        rows = [row(9.19, 84, 0.), row(9.18, 83, .01), row(9.17, 83, .02)]
        self.assertEqual(select(rows), rows[2])
        self.assertEqual(select(rows[:2]), rows[1])
        self.assertEqual(select([rows[0], row(10., 90, 0.)]), rows[0])

    def test_shared_decisions(self):
        g = self.g
        law = exact_law(g, 1.)
        policy = Table(g, cpu(g, law, .018)[0])
        methods = dict(agent=policy, repeat=policy, planner=planner_two)
        with make_env(1) as env:
            for seed in (17, 41, 71):
                groups = paired(env, plan(1), methods, seed)
                self.assertLess(len(groups), len(methods))
                for group in groups:
                    for label in group["labels"]:
                        self.assertEqual(episode(env, plan(1), methods[label], seed), group["row"])

    def test_cuda_matches_original(self):
        if not os.environ.get("ATOMFAB_TEST_CUDA"):
            self.skipTest("Opt in with ATOMFAB_TEST_CUDA=1 on NVIDIA machines")
        for g in (self.small, self.g):
            gpu = Cuda(g)
            for price in (0., .018):
                law = exact_law(g, .75)
                for a, b in zip(cpu(g, law, price), gpu(g, law, price), strict=True):
                    np.testing.assert_array_equal(a, b)


class EvaluationTests(TestCase):
    def test_pairing_guards(self):
        with make_env(1) as env:
            row = episode(env, plan(1), planner_two, 71)
        for step in row["frames"][1:]:
            step["relaxation_fs"] = float(step["event"] in ("exchange", "unintended"))
        groups = [dict(labels=LABELS, row=row)]
        records = [(f, 71, groups) for f in FACTORS]
        _, data = paired_data(records)
        self.assertEqual(data.shape, (5, 27, 1, len(Trial._fields)))
        for bad in (records[:-1], records*2, [(0., 71, groups*2)], [(0., 71, [])]):
            with self.assertRaises(ValueError):
                paired_data(bad)
        row["frames"][1]["relaxation_fs"] += 1.
        with self.assertRaises(ValueError):
            paired_data(records)

    def test_probe_charges_and_resampling_unit(self):
        data = np.zeros((5, 5, 3, len(Trial._fields)))
        for index in range(5):
            data[index, index, :, 0] = 1
        data[..., Trial._fields.index("exposure")] = 9.
        scores = scenario_metrics(data, "adaptive")
        np.testing.assert_allclose(scores[:, 3], 9 + PROBES/N)
        np.testing.assert_allclose(scenario_metrics(data, "exp3")[:, 3], 9.)
        np.testing.assert_allclose(intervals(scores)[0], [20., 20.])

    def test_draw_rejects_old_experiment(self):
        with self.assertRaises(ValueError):
            validate_draw(1218144429, exclude())
