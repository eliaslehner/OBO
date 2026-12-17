"""Small synthetic checks for paired denominators and shared bootstrap draws."""
from dataclasses import replace
from unittest import TestCase

import numpy as np
import pandas as pd

from .analysis import REFERENCES, placement, read_case, thresholds
from .analysis_stats import Bootstrap
from .design import plans


class AnalysisTests(TestCase):
    def setUp(self):
        self.plan = replace(plans()["A1"], episodes=2)
        self.fits = {"agent": [11, 12], "fixed": [0]}
        self.rows = pd.DataFrame([
            dict(method=name, fit=fit, index=i, seed=str(11+i), initial="1 2 3 4",
                 complete=i == 0, damage=i == 1, valid=True, exposure=6+i, actions=4,
                 accuracy_pct=100-25*i, final_distance=i,
                 termination="synthetic_damage" if i else "complete")
            for name in self.fits for fit in self.fits[name] for i in range(2)
        ])

    def test_strict_damage_and_inclusive_cost(self):
        score = dict(completion_pct=85, damage_pct=9.9, exposure=10,
                     low_completion_pct=84.9, high_damage_pct=10, high_exposure=10)
        self.assertEqual(thresholds(score), dict(meets_targets=True, intervals_clear=False))
        score["damage_pct"] = 10
        self.assertFalse(thresholds(score)["meets_targets"])

    def test_matching_keys_and_scenarios(self):
        used = set()
        read_case(self.rows, self.plan, self.fits, used)
        with self.assertRaises(ValueError):
            read_case(self.rows, self.plan, self.fits, used)
        for field in ("initial", "seed", "fit", "index", "complete"):
            altered = self.rows.copy()
            altered.loc[5, field] = {"initial": "1 2 3 5", "seed": "1", "complete": True}.get(field, 3)
            with self.assertRaises(ValueError):
                read_case(altered, self.plan, self.fits, set())

    def test_fixed_comparator_is_paired(self):
        panel, _ = read_case(self.rows, self.plan, self.fits, set())
        a, b = panel.values()
        sampler = Bootstrap(2, 2, 1, draws=20)
        diff, pairs = sampler.pair(a, b, sampler.means(a.data, a.valid), sampler.means(b.data, b.valid))
        np.testing.assert_array_equal(diff, 0)
        self.assertEqual(pairs["both_complete"], 2)

    def test_invalid_is_an_exact_failure_and_excluded_from_paired_costs(self):
        self.rows.loc[0, ["valid", "complete", "termination", "exposure"]] = [False, False, "unstable", 31]
        self.rows.loc[2, "exposure"] = 9
        panel, _ = read_case(self.rows, self.plan, self.fits, set())
        a, b = panel.values()
        sampler = Bootstrap(2, 2, 1, draws=20)
        ma = sampler.means(a.data, a.valid)
        self.assertEqual(ma[0, 0], 25)
        self.assertAlmostEqual(ma[0, 1], 200/3)
        diff, pairs = sampler.pair(a, b, ma, sampler.means(b.data, b.valid))
        self.assertEqual(pairs["paired_valid"], 3)
        self.assertEqual(pairs["both_delta_exposure"], 3)
        np.testing.assert_array_equal(diff[0], [-25, 0, 1, 0, 0])

    def test_crossed_draws_retain_model_dependence_across_targets(self):
        a, b = (Bootstrap(3, 5, i, draws=100) for i in (1, 2))
        np.testing.assert_array_equal(a.fits, b.fits)
        self.assertFalse(np.array_equal(a.scenarios, b.scenarios))
        values = np.arange(15).reshape(5, 3, 1)
        estimate = a.aggregate(values)
        product = np.einsum("kf,ks,fsd->kd", a.fits, a.scenarios, values)
        np.testing.assert_allclose(estimate, product)
        fit_only = np.repeat(values[:, :1], 3, axis=1)
        np.testing.assert_allclose(a.aggregate(fit_only), b.aggregate(fit_only))

    def test_change_in_initial_occupancy_only(self):
        samples = {}
        for method in ("agent", *REFERENCES):
            for case, p in (("original", .25), ("centered", .75)):
                samples[case, method] = (np.full(5, p), np.full(5, 90), np.full(5, 50))
        for row in placement(samples):
            self.assertEqual(row["mix_pp"], 20)
            self.assertEqual(row["within_pp"], 0)
            self.assertEqual(row["gap_pp"], 20)
