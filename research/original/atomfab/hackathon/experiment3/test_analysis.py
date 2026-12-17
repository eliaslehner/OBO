import unittest

import numpy as np

from .analysis import contrast, trial, weights


def row(events):
    frames = [dict(sites=[10])]
    for event, site in events:
        frames.append(dict(event=event, sites=[site], focus=9, step_exposure=1))
    return dict(initial=[10], frames=frames,
                metrics=dict(exact_completion=True, damage_events=0, termination="complete",
                             accuracy_pct=100, actions=len(events), exposure=len(events)))


class AnalysisTests(unittest.TestCase):
    def test_last_entry_not_first(self):
        e = trial(row([("unintended", 11), ("exchange", 10), ("exchange", 11)]))
        self.assertEqual(e["indirect_complete"], 0)
        self.assertEqual(e["repeated"], 1)
        e = trial(row([("miss", 10), ("miss", 10), ("unintended", 11)]))
        self.assertEqual(e["indirect_complete"], 1)
        self.assertEqual(e["repeated"], 0)

    def test_paired_resampling_over_scenarios(self):
        def data(a):
            result = np.array(a)
            return dict(complete=result, damage=1-result, exposure=result*2, actions=result)
        a = data([[1, 0], [0, 1]])
        b = data([[0, 1], [1, 0]])
        c = contrast(a, b, weights(2))
        self.assertEqual((c["delta_pp"], c["low_pp"], c["high_pp"]), (0, 0, 0))
        c = contrast(a, data([[0, 0]]), weights(2))
        self.assertEqual((c["wins"], c["losses"], c["delta_pp"]), (2, 0, 50))
        self.assertEqual(c["high_damage_pp"], -50)
        self.assertIsNone(c["joint_delta_actions"])
