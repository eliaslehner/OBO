"""Audit development episodes without unlocking test layouts."""
import unittest
import numpy as np
from . import TASKS, SCENARIOS
from .episodes import environment, episode
from .policy import Network, features, outcomes, occupancy, geometry
from .train import VAL, training_cases, SEEDS


class Checks(unittest.TestCase):
    def test_feature_prior_matches_training(self):
        from .run import feature_prior
        for scenario in SCENARIOS:
            self.assertEqual(feature_prior("phys_rl", scenario), "conservative")
            self.assertEqual(feature_prior("ctmc_planner", scenario), scenario)

    def test_disjoint_development(self):
        draws = [r[3] for r in VAL] + [r[3] for s in SEEDS for r in training_cases(s)]
        self.assertEqual(len(set(draws)), len(draws))

    def test_visible_action_invariance(self):
        for task in TASKS:
            rows = []
            for scenario in SCENARIOS:
                env = environment(task, 0, scenario, "train", 60, "fixed")
                obs, info = env.reset(seed=8410, options={"beam_keV": 60.})
                mask = info["model_applicability_mask"]
                ids, x, score = features(obs, mask, obs["budget"])
                rows.append(x)
                for j in (np.argmax(score), np.argmax(Network(1)(x))):
                    self.assertTrue(env.legal_action_mask()[ids[j]])
                # Relabel slots without moving any Si. Compare corresponding action values.
                si = np.flatnonzero(obs["si_at_site"])
                labels = obs["atom_at_site"].copy()
                labels[si] = labels[si[::-1]]
                altered = dict(obs, atom_at_site=labels)
                _, flipped, _ = features(altered, mask.reshape(-1, 9)[::-1].ravel(), obs["budget"])
                np.testing.assert_allclose(np.sort(x, axis=0), np.sort(flipped, axis=0))
                a = occupancy(obs)[0]
                b = next(int(i) for i in geometry(len(labels)).neighbors[a] if i not in si)
                p, _ = outcomes(len(labels), occupancy(obs), a, b, 60, "conservative")
                np.testing.assert_allclose(p.sum(1), 1.)
                self.assertTrue((np.diff(p[:, 6]) >= 0).all())
            np.testing.assert_array_equal(rows[0], rows[2])

    def test_repeat(self):
        args = (TASKS[0], 1, "nominal", 8410, "ctmc_planner")
        a = episode(*args, split="train", trace=True)
        b = episode(*args, split="train", trace=True)
        self.assertEqual(a, b)
        self.assertAlmostEqual(sum(s["dwell_s"] for s in a["steps"]), a["trial"]["dwell_s"])

    def test_clustered_bootstrap(self):
        from .analysis import paired_difference
        ref = np.arange(12.).reshape(2, 6, 1, 1)
        agent = ref + np.arange(5.)[None, None, :, None]
        for value in paired_difference(agent, ref, draws=100):
            np.testing.assert_allclose(value, [2.])


if __name__ == "__main__":
    unittest.main()
