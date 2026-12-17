"""Checks for strict cutoffs, paired starts and controller contrasts."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import analysis
from .policy import CASES, LABELS, declaration, environment
from experiment4.environment import episode
from y_lab.contract import planner_two


class AnalysisTests(TestCase):
    def test_strict_damage_and_inclusive_completion(self):
        data = np.zeros((100, 7))
        data[:85, 0] = 100
        data[85:94, 1] = 100
        starts = np.tile([2, 3, 10, 11], (100, 1))
        row = analysis.describe(starts, data)
        self.assertTrue(row["meets_targets"])
        self.assertFalse(row["intervals_clear"])
        self.assertAlmostEqual(row["low_completion_pct"], 76.7164, places=3)
        data[94, 1] = 100
        self.assertFalse(analysis.describe(starts, data)["meets_targets"])
        data[94, 1] = data[84, 0] = 0
        self.assertFalse(analysis.describe(starts, data)["meets_targets"])

    def test_paired_contrasts(self):
        # Identical seed-dependent successes must cancel in every resample.
        data = np.zeros((4, len(LABELS), 7))
        data[::2, :, 0] = 100
        data[:, LABELS.index("risk"), 2] = 3
        for row in analysis.contrasts("centered", data):
            for prefix in ("delta_", "low_", "high_"):
                self.assertEqual(row[prefix + "completion_pct"], 0)
                self.assertEqual(row[prefix + "exposure"], 3)

    @patch.object(analysis, "N", 1)
    def test_pairing_and_frame_checks_for_each_target(self):
        for case in CASES:
            plan = declaration(case)
            with environment(plan) as env:
                row = episode(env, plan, planner_two, 71)
            for f in row["frames"][1:]:
                f["relaxation_fs"] = float(f["event"] in ("exchange", "unintended"))
            groups = [dict(labels=LABELS, row=row)]
            _, data = analysis.paired_data([(71, groups)], case)
            self.assertEqual(data.shape, (1, len(LABELS), 7))
            for bad in ([], [(71, groups)] * 2, [(71, groups * 2)], [(71, [])]):
                with self.assertRaises(ValueError):
                    analysis.paired_data(bad, case)
            other = deepcopy(row)
            other["frames"][0]["sites_by_slot"].reverse()
            split = [dict(labels=LABELS[:1], row=row), dict(labels=LABELS[1:], row=other)]
            with self.assertRaises(ValueError):
                analysis.paired_data([(71, split)], case)
            row["frames"][-1]["relaxation_fs"] += 1
            with self.assertRaises(ValueError):
                analysis.paired_data([(71, groups)], case)
