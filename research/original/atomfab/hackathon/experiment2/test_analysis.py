import unittest

import numpy as np

from .analysis import contrast, interval, metrics
from .diagnose import reversals


class PairingTests(unittest.TestCase):
    def test_return_is_not_a_stationary_miss(self):
        def count(sites):
            return reversals(dict(frames=[dict(sites=[x]) for x in sites]))
        self.assertEqual(count([3, 3, 3, 12, 12]), 0)
        self.assertEqual(count([3, 12, 3, 12]), 2)

    def test_scenario_is_sampling_unit(self):
        paired = interval([[1, -1], [-1, 1], [0, 0]])
        self.assertEqual(paired, {"delta_pp": 0, "low_pp": 0, "high_pp": 0})
        with self.assertRaises(ValueError):
            interval([1, 0])

    def test_joint_cost_and_gains(self):
        a = dict(success=np.array([[1, 0, 1]]), occupied=np.array([[True, False, False]]),
                 actions=np.array([[3, 5, 6]]), exposure=np.array([[6, 10, 12]]))
        b = dict(success=np.array([[0, 1, 1]]), actions=np.array([[3, 4, 4]]),
                 exposure=np.array([[6, 8, 8]]))
        d = contrast(a, b)
        self.assertEqual((d["wins"], d["losses"], d["joint"]), (1, 1, 1))
        self.assertEqual((d["occupied_gain"], d["empty_gain"]), (1, -1))
        self.assertEqual((d["joint_actions_delta"], d["joint_exposure_delta"]), (2, 4))

    def test_vacancy_even_if_refilled(self):
        def row(sites):
            return dict(initial=sites[0], frames=[dict(sites=s) for s in sites],
                        metrics=dict(exact_completion=False, damage_events=0, accuracy_pct=50,
                                     actions=2, exposure=4))
        rows = [row([[11], [10], [11]]), row([[10], [11], [10]]), row([[11], [11], [11]])]
        self.assertEqual(metrics(rows)["vacated"].tolist(), [True, False, False])
