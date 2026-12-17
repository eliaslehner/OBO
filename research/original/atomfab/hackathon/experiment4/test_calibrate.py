"""Check likelihood endpoints, probe selection and the independent replay trace."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from .calibrate import EVENTS, eligible, estimate, fit
from .environment import make_env


class CalibrationTests(unittest.TestCase):
    def test_posterior_matches_direct_enumeration(self):
        grid = np.arange(101) / 100
        for unintended, misses in [(0, 0), (0, 8), (2, 0), (3, 12)]:
            w = (.17 * grid) ** unintended * (.442 + .17 * (1 - grid)) ** misses
            expected = float(w @ grid / w.sum())
            for hits, damage in [(0, 0), (122, 7)]:
                counts = dict(exchange=hits, damage=damage, unintended=unintended, miss=misses)
                self.assertAlmostEqual(estimate(counts), expected)
        with self.assertRaises(ValueError):
            estimate(dict(exchange=0, damage=0, unintended=-1, miss=1))
        with self.assertRaises(ValueError):
            estimate(dict(miss=3))

    def test_alternatives_and_dose(self):
        mask = np.zeros((4, 3, 3), dtype=bool)
        mask[0, :2] = True
        mask[1, 0] = True
        mask[2, 1:] = True
        rates = np.zeros((16, 3, 4), dtype=np.float32)
        rates[:, 0, 0] = .38
        rates[5, 0, 0] = .22
        obs = dict(si_at_site=np.ones(4), atom_at_site=np.arange(4),
                   neighbors=np.arange(4, 16).reshape(4, 3), site_rates=rates,
                   action_mask=mask.ravel())
        # Atom 0 has a sensitive alternative. Atom 1 has no alternative.
        np.testing.assert_array_equal(eligible(obs), [0, 21, 24])
        mask[:, 1:] = False
        self.assertEqual(eligible(obs).size, 0)

    @patch("experiment4.calibrate.PROBES", 24)
    def test_short_fast_trace(self):
        result = json.loads(json.dumps(fit(.5, 1112, backend="fast")))
        self.assertEqual(result, fit(.5, 1112, backend="fast"))
        self.assertEqual(result["exposure"], 24)
        self.assertEqual(result["episodes"], len({ep["seed"] for ep in result["trace"]}))
        counts = dict.fromkeys(EVENTS, 0)
        with make_env(.5) as env:
            for ep in result["trace"]:
                obs, _ = env.reset(seed=ep["seed"])
                for action, event in ep["probes"]:
                    self.assertIn(action, eligible(obs))
                    obs, _, _, _, info = env.step(action)
                    self.assertEqual(info["event"], event)
                    counts[event] += 1
        self.assertEqual(sum(counts.values()), 24)
        self.assertEqual(result["counts"], counts)
        self.assertEqual(result["estimate"], estimate(counts))
