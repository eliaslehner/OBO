"""Verify the stress intervention against unmodified Gym rollouts."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from atomfab_gym import silicon_sites
from atomfab_gym.evaluation.policy import evaluate
from y_lab.contract import make_evaluation_plan, planner_two
from .environment import episode, laws, make_env, plan


class EnvironmentTests(unittest.TestCase):
    def test_nominal_reproduces_gym(self):
        self.assertEqual(plan(8, "hybrid"), make_evaluation_plan("y-risk", episodes=8))
        declaration = plan(8)
        reference = evaluate(declaration, planner_two, seed=997)["runs"]["policy"]
        with make_env(1) as env:
            for expected in reference:
                for field in ("inference_s", "simulator_s", "episode_s"):
                    del expected["metrics"][field]
                actual = episode(env, declaration, planner_two, expected["episode_seed"])
                self.assertEqual(actual, expected)

    def test_laws(self):
        nominal = laws(1)
        for factor in (0, .35, 1):
            tables = json.loads(json.dumps(laws(factor), allow_nan=False))
            for name in ("ordinary", "sensitive"):
                base, actual = nominal[name], tables[name]
                self.assertEqual(actual["exchange"], base["exchange"])
                self.assertEqual(actual["damage"], base["damage"])
                slip = np.asarray(base["unintended"])
                np.testing.assert_allclose(actual["unintended"], factor * slip)
                np.testing.assert_allclose(actual["miss"], base["miss"] + (1 - factor) * slip)
                np.testing.assert_allclose(np.sum(list(actual.values()), axis=0), 1)
        for invalid in (-.01, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                make_env(invalid)

    def test_endpoint_draws_and_repeated_resets(self):
        # Both first commands have another legal landing. The paired draw is
        # an unintended move under the nominal law at an ordinary / sensitive focus.
        with make_env(0) as zero, make_env(1) as nominal:
            for seed, command, focus in [(0, 0, 2), (8, 3, 4), (0, 0, 2)]:
                a, _ = zero.reset(seed=seed)
                b, _ = nominal.reset(seed=seed)
                for key in b:
                    np.testing.assert_array_equal(a[key], b[key])
                x, _, _, _, ix = zero.step(command)
                y, _, _, _, iy = nominal.step(command)
                self.assertEqual((ix["selected_site"], iy["selected_site"]), (focus, focus))
                self.assertEqual((ix["event"], iy["event"]), ("miss", "unintended"))
                for obs in (x, y):
                    np.testing.assert_array_equal(obs["site_rates"], b["site_rates"])

    def test_validation(self):
        def protected(obs):
            neighbors = obs["neighbors"][list(silicon_sites(obs))]
            return int(3 * np.flatnonzero(obs["protected"][neighbors])[0])

        with make_env(.5) as env:
            with self.assertRaisesRegex(ValueError, "declaration"):
                episode(env, plan(1, "hybrid"), planner_two, 1)
            for bad in (lambda obs: -1, lambda obs: 1 / 0, protected):
                with self.assertRaisesRegex(ValueError, "Invalid trial"):
                    episode(env, plan(1), bad, 0)
            row = episode(env, plan(1), planner_two, 0)
            row["frames"][1]["remaining_exposure"] += 1
            with patch("experiment4.environment._episode", return_value=row):
                row["metrics"].update(inference_s=0, simulator_s=0, episode_s=0)
                with self.assertRaisesRegex(ValueError, "budget"):
                    episode(env, plan(1), planner_two, 0)
