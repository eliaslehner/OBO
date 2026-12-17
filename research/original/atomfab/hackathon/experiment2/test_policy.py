"""Policy checks use synthetic reset fixtures only. Neither split enters these tests."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from atomfab_gym import FabricationEnv, decode_action, silicon_sites
from y_lab.contract import build_design, build_settings
from y_lab.route_q import RouteQAgent
from .evaluate import ranking
from .policy import ARMS, FORMAT, Policy, augmented_state, departure_flags, intervene, load_policies


class PolicyTests(unittest.TestCase):
    def test_flag_is_an_origin_property(self):
        obs = {"target_si": np.array([[False, True, True, False]]),
               "site_rates": np.zeros((4, 3, 4))}
        obs["site_rates"][[0, 2], 0, 2] = .25
        state = {"greedy": {"origin_site": 2, "focus_site": 1},
                 "planner": {"origin_site": 0, "focus_site": 2}}
        self.assertEqual(departure_flags(obs, state), (True, False))
        obs["site_rates"][2, 0, 2] = .1
        self.assertEqual(departure_flags(obs, state), (False, False))

    def test_filter_truth_table(self):
        for choice in (0, 1):
            for flag in (False, True):
                self.assertEqual(intervene(choice, (flag, flag)), choice)
            self.assertEqual(intervene(choice, (True, False)), 1)
            self.assertEqual(intervene(choice, (False, True)), 0)

    def test_real_disagreement_and_checkpoint_reload(self):
        with FabricationEnv(build_design("y-risk"), build_settings(), backend="fast") as env:
            for seed in range(500):
                obs, _ = env.reset(seed=seed)
                key, state, flags = augmented_state(obs)
                if flags == (True, False):
                    break
            else:
                self.fail("No example of an avoidable departure found")
        greedy, planner = state["candidates"]
        self.assertEqual(silicon_sites(obs)[decode_action(greedy)[0]], state["greedy"]["origin_site"])
        self.assertEqual(Policy("features", RouteQAgent())(obs), greedy)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            RouteQAgent().save(root / "router.json")
            (root / "features.json").write_text(json.dumps({"format": FORMAT, "q": {key: [0., 1.]}}))
            policies = load_policies(root)
            self.assertEqual([policies[arm](obs) for arm in ARMS], [greedy, planner, planner, planner])
            self.assertEqual(policies["filter"].stats["overrides"], 1)
            self.assertEqual(policies["both"].stats["overrides"], 0)
            self.assertEqual(policies["router"].stats["unseen"], 1)
            self.assertEqual(policies["features"].stats["unseen"], 0)
            (root / "features.json").write_text((root / "router.json").read_text())
            with self.assertRaises(ValueError):
                load_policies(root)

    def test_ranking_ties(self):
        t = {name: dict(complete=5, damage=2, exposure=30) for name in ARMS}
        self.assertEqual(ranking(t), list(ARMS))
        t["both"]["exposure"] -= 1
        t["filter"]["damage"] -= 1
        t["features"]["complete"] += 1
        self.assertEqual(ranking(t), ["features", "filter", "both", "router"])
