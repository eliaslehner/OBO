"""Lightweight unit and hybrid-equivalence tests for y_lab.rewards."""

from __future__ import annotations

import json
import math
import pickle
import sys
import unittest
from pathlib import Path
from types import MappingProxyType

import numpy as np
from atomfab_gym import (
    FabricationEnv,
    RewardTransition,
    RunSettings,
    StructureDesign,
    decode_action,
    legal_actions,
    silicon_sites,
)
from atomfab_gym.environments.lattice import Lattice

HACKATHON_DIR = Path(__file__).resolve().parents[1]
if str(HACKATHON_DIR) not in sys.path:
    sys.path.insert(0, str(HACKATHON_DIR))

from y_lab.contract import (  # noqa: E402
    build_design,
    build_settings,
    fixed_two,
    load_config,
    make_env,
)
from y_lab.rewards import (  # noqa: E402
    DAMAGE8_WEIGHTS,
    REWARD_NAMES,
    SHAPED_WEIGHTS,
    SPARSE_WEIGHTS,
    ShapedRewardWeights,
    all_reward_specs,
    damage8,
    filled_edges,
    get_reward_fn,
    get_reward_spec,
    get_reward_weights,
    shaped,
    sparse,
)

STARTER_NOTEBOOK = HACKATHON_DIR / "starter.ipynb"

Y_DESIGN = StructureDesign(
    name="Y",
    nx=3,
    ny=2,
    target=(3, 11, 12, 13),
    protected=(6,),
    sensitive=(4,),
)
Y_RISK_DESIGN = StructureDesign(
    name="Y with sensitive arm",
    nx=3,
    ny=2,
    target=(3, 11, 12, 13),
    protected=(6,),
    sensitive=(4, 11),
)
SWARM_SETTINGS = RunSettings(displacement=3, actions=18, exposure=32, scenario="fabrication")


def _load_starter_objectives() -> dict:
    """Execute only the starter notebook's objectives cell in an isolated namespace."""
    notebook = json.loads(STARTER_NOTEBOOK.read_text(encoding="utf-8"))
    cells = {cell.get("id"): cell for cell in notebook["cells"]}
    objectives_source = "".join(cells["objectives"]["source"])
    namespace = {"RewardTransition": RewardTransition}
    exec(objectives_source, namespace)
    return namespace


def _make_obs(neighbors: np.ndarray, si_sites: tuple[int, ...], target_sites: tuple[int, ...]) -> MappingProxyType:
    n_sites = neighbors.shape[0]
    si_at_site = np.zeros(n_sites, dtype=np.int8)
    si_at_site[list(si_sites)] = 1
    target_si = np.zeros((1, n_sites), dtype=np.int8)
    target_si[0, list(target_sites)] = 1
    return MappingProxyType(
        {
            "si_at_site": si_at_site,
            "target_si": target_si,
            "neighbors": neighbors.astype(np.int32),
        }
    )


def _assert_info_equal_excluding_rewards(test_case: unittest.TestCase, left: dict, right: dict) -> None:
    left_keys = set(left.keys()) - {"reward_terms"}
    right_keys = set(right.keys()) - {"reward_terms"}
    test_case.assertEqual(left_keys, right_keys)
    for key in sorted(left_keys):
        lv, rv = left[key], right[key]
        if isinstance(lv, np.ndarray) or isinstance(rv, np.ndarray):
            test_case.assertTrue(np.array_equal(lv, rv), f"Mismatch in info[{key!r}]")
        else:
            test_case.assertEqual(lv, rv, f"Mismatch in info[{key!r}]")


def _assert_obs_equal(test_case: unittest.TestCase, left: dict, right: dict) -> None:
    test_case.assertEqual(set(left.keys()), set(right.keys()))
    for key in sorted(left.keys()):
        test_case.assertTrue(np.array_equal(left[key], right[key]), f"Mismatch in obs[{key!r}]")


class TestRewards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.starter = _load_starter_objectives()
        cls.lattice = Lattice(3, 2)

    def test_names_weights_and_starter_match(self) -> None:
        self.assertEqual(REWARD_NAMES, ("shaped", "sparse", "damage8"))
        self.assertEqual(dict(SHAPED_WEIGHTS), self.starter["WEIGHT"])

        # damage8 must differ from shaped ONLY in the damage penalty (4 -> 8).
        self.assertEqual(set(DAMAGE8_WEIGHTS.keys()), set(SHAPED_WEIGHTS.keys()))
        for key in SHAPED_WEIGHTS:
            if key == "damage":
                self.assertEqual(SHAPED_WEIGHTS[key], 4.0)
                self.assertEqual(DAMAGE8_WEIGHTS[key], 8.0)
            else:
                self.assertEqual(DAMAGE8_WEIGHTS[key], SHAPED_WEIGHTS[key])

        # Module weight tables must be immutable.
        with self.assertRaises(TypeError):
            SHAPED_WEIGHTS["damage"] = 99.0  # type: ignore[index]
        with self.assertRaises(TypeError):
            DAMAGE8_WEIGHTS["damage"] = 99.0  # type: ignore[index]
        with self.assertRaises(TypeError):
            SPARSE_WEIGHTS["completion"] = 2.0  # type: ignore[index]

    def test_filled_edges_and_exact_numerical_terms_on_synthetic_transitions(self) -> None:
        neighbors = self.lattice.neighbors
        target = (3, 11, 12, 13)

        # Verify Y target connectivity: site 12 is the center connected to 3, 11, and 13.
        self.assertEqual(filled_edges(_make_obs(neighbors, (0, 1, 2, 5), target)), 0)
        self.assertEqual(filled_edges(_make_obs(neighbors, (0, 1, 12, 5), target)), 0)
        self.assertEqual(filled_edges(_make_obs(neighbors, (0, 11, 12, 5), target)), 1)
        self.assertEqual(filled_edges(_make_obs(neighbors, (3, 11, 12, 5), target)), 2)
        self.assertEqual(filled_edges(_make_obs(neighbors, (3, 11, 12, 13), target)), 3)

        cases = [
            # 1. Progressing exchange that adds a filled target-target edge.
            (
                "progress_exchange",
                _make_obs(neighbors, (0, 1, 12, 5), target),
                _make_obs(neighbors, (0, 11, 12, 5), target),
                {
                    "event": "exchange",
                    "success": False,
                    "distance_delta": -1,
                    "occupancy_delta": 1,
                    "step_exposure": 2,
                },
                False,
                False,
                {
                    "distance": 1.0,
                    "occupancy": 0.5,
                    "geometry": 0.2,
                    "completion": 0.0,
                    "exposure": -0.16,
                    "action": -0.02,
                    "damage": 0.0,
                },
                0.0,
            ),
            # 2. Verified exact completion.
            (
                "completion_exchange",
                _make_obs(neighbors, (3, 11, 12, 5), target),
                _make_obs(neighbors, (3, 11, 12, 13), target),
                {
                    "event": "exchange",
                    "success": True,
                    "distance_delta": -1,
                    "occupancy_delta": 1,
                    "step_exposure": 1,
                },
                True,
                False,
                {
                    "distance": 1.0,
                    "occupancy": 0.5,
                    "geometry": 0.2,
                    "completion": 6.0,
                    "exposure": -0.08,
                    "action": -0.02,
                    "damage": 0.0,
                },
                1.0,
            ),
            # 3. Unintended exchange moving away from target and breaking a target bond.
            (
                "unintended_regression",
                _make_obs(neighbors, (3, 11, 12, 5), target),
                _make_obs(neighbors, (3, 10, 12, 5), target),
                {
                    "event": "unintended",
                    "success": False,
                    "distance_delta": 1,
                    "occupancy_delta": -1,
                    "step_exposure": 3,
                },
                False,
                False,
                {
                    "distance": -1.0,
                    "occupancy": -0.5,
                    "geometry": -0.2,
                    "completion": 0.0,
                    "exposure": -0.24,
                    "action": -0.02,
                    "damage": 0.0,
                },
                0.0,
            ),
            # 4. Miss event.
            (
                "miss",
                _make_obs(neighbors, (0, 11, 12, 5), target),
                _make_obs(neighbors, (0, 11, 12, 5), target),
                {
                    "event": "miss",
                    "success": False,
                    "distance_delta": 0,
                    "occupancy_delta": 0,
                    "step_exposure": 2,
                },
                False,
                False,
                {
                    "distance": 0.0,
                    "occupancy": 0.0,
                    "geometry": 0.0,
                    "completion": 0.0,
                    "exposure": -0.16,
                    "action": -0.02,
                    "damage": 0.0,
                },
                0.0,
            ),
            # 5. Damage event: isolates damage penalty (-4 vs -8).
            (
                "damage",
                _make_obs(neighbors, (0, 11, 12, 5), target),
                _make_obs(neighbors, (0, 11, 12, 5), target),
                {
                    "event": "damage",
                    "success": False,
                    "distance_delta": 0,
                    "occupancy_delta": 0,
                    "step_exposure": 3,
                },
                True,
                False,
                {
                    "distance": 0.0,
                    "occupancy": 0.0,
                    "geometry": 0.0,
                    "completion": 0.0,
                    "exposure": -0.24,
                    "action": -0.02,
                    "damage": -4.0,
                },
                0.0,
            ),
            # 6. Invalid / unstable events (event != "damage").
            (
                "invalid",
                _make_obs(neighbors, (0, 11, 12, 5), target),
                _make_obs(neighbors, (0, 11, 12, 5), target),
                {
                    "event": "invalid",
                    "success": False,
                    "distance_delta": 0,
                    "occupancy_delta": 0,
                    "step_exposure": 0,
                },
                False,
                False,
                {
                    "distance": 0.0,
                    "occupancy": 0.0,
                    "geometry": 0.0,
                    "completion": 0.0,
                    "exposure": 0.0,
                    "action": -0.02,
                    "damage": 0.0,
                },
                0.0,
            ),
            (
                "unstable",
                _make_obs(neighbors, (0, 11, 12, 5), target),
                _make_obs(neighbors, (0, 11, 12, 5), target),
                {
                    "event": "unstable",
                    "success": False,
                    "distance_delta": 0,
                    "occupancy_delta": 0,
                    "step_exposure": 2,
                },
                True,
                False,
                {
                    "distance": 0.0,
                    "occupancy": 0.0,
                    "geometry": 0.0,
                    "completion": 0.0,
                    "exposure": -0.16,
                    "action": -0.02,
                    "damage": 0.0,
                },
                0.0,
            ),
        ]

        starter_shaped = self.starter["shaped"]
        starter_sparse = self.starter["sparse"]
        starter_edges = self.starter["filled_edges"]

        for label, prev_obs, curr_obs, info, terminated, truncated, expected_shaped, expected_sparse in cases:
            with self.subTest(case=label):
                transition = RewardTransition(
                    previous=prev_obs,
                    action=0,
                    current=curr_obs,
                    terminated=terminated,
                    truncated=truncated,
                    info=MappingProxyType(info),
                )
                self.assertEqual(filled_edges(prev_obs), starter_edges(prev_obs))
                self.assertEqual(filled_edges(curr_obs), starter_edges(curr_obs))

                s_val = sparse(transition)
                sh_terms = shaped(transition)
                d8_terms = damage8(transition)

                self.assertEqual(s_val, expected_sparse)
                self.assertEqual(s_val, starter_sparse(transition))
                self.assertTrue(math.isfinite(s_val))

                ref_terms = starter_shaped(transition)
                self.assertEqual(set(sh_terms.keys()), set(expected_shaped.keys()))
                self.assertEqual(set(sh_terms.keys()), set(ref_terms.keys()))
                self.assertEqual(set(d8_terms.keys()), set(sh_terms.keys()))

                for k, exp in expected_shaped.items():
                    self.assertAlmostEqual(sh_terms[k], exp, places=12)
                    self.assertAlmostEqual(sh_terms[k], float(ref_terms[k]), places=12)
                    self.assertTrue(math.isfinite(sh_terms[k]))
                    self.assertTrue(math.isfinite(d8_terms[k]))
                    if k == "damage" and info["event"] == "damage":
                        self.assertAlmostEqual(d8_terms[k], -8.0, places=12)
                    else:
                        self.assertAlmostEqual(d8_terms[k], sh_terms[k], places=12)

                expected_diff = -4.0 if info["event"] == "damage" else 0.0
                self.assertAlmostEqual(sum(d8_terms.values()) - sum(sh_terms.values()), expected_diff, places=12)

                # Factory callables must match top-level functions identically.
                self.assertEqual(get_reward_fn("sparse")(transition), s_val)
                self.assertEqual(get_reward_fn("shaped")(transition), sh_terms)
                self.assertEqual(get_reward_fn("damage8")(transition), d8_terms)

    def test_hybrid_trajectory_invariance_on_y_and_y_risk(self) -> None:
        starter_shaped = self.starter["shaped"]
        starter_sparse = self.starter["sparse"]

        for target_name, design in (("y", Y_DESIGN), ("y-risk", Y_RISK_DESIGN)):
            with (
                FabricationEnv(design, SWARM_SETTINGS, manual=False, reward_fn=get_reward_fn("shaped"), backend="hybrid") as env_shaped,
                FabricationEnv(design, SWARM_SETTINGS, manual=False, reward_fn=get_reward_fn("sparse"), backend="hybrid") as env_sparse,
                FabricationEnv(design, SWARM_SETTINGS, manual=False, reward_fn=get_reward_fn("damage8"), backend="hybrid") as env_damage8,
            ):
                for seed in (101, 211):
                    with self.subTest(target=target_name, seed=seed):
                        obs_sh, info_sh = env_shaped.reset(seed=seed)
                        obs_sp, info_sp = env_sparse.reset(seed=seed)
                        obs_d8, info_d8 = env_damage8.reset(seed=seed)

                        _assert_obs_equal(self, obs_sh, obs_sp)
                        _assert_obs_equal(self, obs_sh, obs_d8)
                        _assert_info_equal_excluding_rewards(self, info_sh, info_sp)
                        _assert_info_equal_excluding_rewards(self, info_sh, info_d8)

                        # Run up to 8 deterministic legal actions per episode to stay lightweight.
                        for step_idx in range(8):
                            legal = legal_actions(obs_sh)
                            self.assertGreater(len(legal), 0)
                            action = int(legal[(seed + step_idx * 5) % len(legal)])
                            prev_obs = {k: v.copy() for k, v in obs_sh.items()}

                            obs_sh, r_sh, term_sh, trunc_sh, info_sh = env_shaped.step(action)
                            obs_sp, r_sp, term_sp, trunc_sp, info_sp = env_sparse.step(action)
                            obs_d8, r_d8, term_d8, trunc_d8, info_d8 = env_damage8.step(action)

                            self.assertEqual((term_sh, trunc_sh), (term_sp, trunc_sp))
                            self.assertEqual((term_sh, trunc_sh), (term_d8, trunc_d8))
                            _assert_obs_equal(self, obs_sh, obs_sp)
                            _assert_obs_equal(self, obs_sh, obs_d8)
                            _assert_info_equal_excluding_rewards(self, info_sh, info_sp)
                            _assert_info_equal_excluding_rewards(self, info_sh, info_d8)

                            # Finite rewards matching summed reward_terms.
                            for reward_val, info_dict in ((r_sh, info_sh), (r_sp, info_sp), (r_d8, info_d8)):
                                self.assertTrue(math.isfinite(reward_val))
                                self.assertAlmostEqual(reward_val, sum(info_dict["reward_terms"].values()), places=12)

                            # Exact reward comparisons against starter formulas and damage8 isolation.
                            transition = RewardTransition(
                                previous=MappingProxyType(prev_obs),
                                action=action,
                                current=MappingProxyType(obs_sh),
                                terminated=term_sh,
                                truncated=trunc_sh,
                                info=MappingProxyType(info_sh),
                            )
                            self.assertEqual(r_sp, float(bool(info_sh["success"])))
                            self.assertEqual(r_sp, starter_sparse(transition))
                            expected_starter = starter_shaped(transition)
                            self.assertEqual(set(info_sh["reward_terms"].keys()), set(expected_starter.keys()))
                            for k, v in expected_starter.items():
                                self.assertAlmostEqual(info_sh["reward_terms"][k], float(v), places=12)

                            expected_diff = -4.0 if info_sh["event"] == "damage" else 0.0
                            self.assertAlmostEqual(r_d8 - r_sh, expected_diff, places=12)
                            for k in info_sh["reward_terms"]:
                                if k == "damage" and info_sh["event"] == "damage":
                                    self.assertAlmostEqual(info_d8["reward_terms"][k], -8.0, places=12)
                                    self.assertAlmostEqual(info_sh["reward_terms"][k], -4.0, places=12)
                                else:
                                    self.assertAlmostEqual(
                                        info_d8["reward_terms"][k], info_sh["reward_terms"][k], places=12
                                    )

                            if term_sh or trunc_sh:
                                break

    def test_hybrid_real_damage_event_isolation(self) -> None:
        """Trigger a real hybrid damage event on y-risk and verify exact -4.0 damage8 delta."""
        observed_damage = False
        with (
            FabricationEnv(Y_RISK_DESIGN, SWARM_SETTINGS, manual=False, reward_fn=get_reward_fn("shaped"), backend="hybrid") as env_shaped,
            FabricationEnv(Y_RISK_DESIGN, SWARM_SETTINGS, manual=False, reward_fn=get_reward_fn("sparse"), backend="hybrid") as env_sparse,
            FabricationEnv(Y_RISK_DESIGN, SWARM_SETTINGS, manual=False, reward_fn=get_reward_fn("damage8"), backend="hybrid") as env_damage8,
        ):
            for seed in range(500, 515):
                obs_sh, _ = env_shaped.reset(seed=seed)
                obs_sp, _ = env_sparse.reset(seed=seed)
                obs_d8, _ = env_damage8.reset(seed=seed)
                _assert_obs_equal(self, obs_sh, obs_sp)
                _assert_obs_equal(self, obs_sh, obs_d8)

                for _ in range(10):
                    legal = legal_actions(obs_sh)
                    sites = silicon_sites(obs_sh)
                    # Select the legal command with the highest damage rate (channel index 2).
                    def damage_prob(cmd: int) -> float:
                        slot, direction, exposure = decode_action(int(cmd))
                        focus = int(obs_sh["neighbors"][sites[slot], direction])
                        return float(obs_sh["site_rates"][focus, exposure - 1, 2])

                    action = int(max(legal, key=damage_prob))
                    obs_sh, r_sh, term_sh, trunc_sh, info_sh = env_shaped.step(action)
                    obs_sp, r_sp, term_sp, trunc_sp, info_sp = env_sparse.step(action)
                    obs_d8, r_d8, term_d8, trunc_d8, info_d8 = env_damage8.step(action)

                    self.assertEqual((term_sh, trunc_sh), (term_sp, trunc_sp))
                    self.assertEqual((term_sh, trunc_sh), (term_d8, trunc_d8))
                    _assert_obs_equal(self, obs_sh, obs_sp)
                    _assert_obs_equal(self, obs_sh, obs_d8)
                    _assert_info_equal_excluding_rewards(self, info_sh, info_sp)
                    _assert_info_equal_excluding_rewards(self, info_sh, info_d8)

                    if info_sh["event"] == "damage":
                        observed_damage = True
                        self.assertTrue(term_sh)
                        self.assertFalse(trunc_sh)
                        self.assertEqual(r_sp, 0.0)
                        self.assertAlmostEqual(info_sh["reward_terms"]["damage"], -4.0, places=12)
                        self.assertAlmostEqual(info_d8["reward_terms"]["damage"], -8.0, places=12)
                        self.assertAlmostEqual(r_d8 - r_sh, -4.0, places=12)
                        break
                    if term_sh or trunc_sh:
                        break
                if observed_damage:
                    break

        self.assertTrue(observed_damage, "Expected at least one real hybrid damage event on y-risk")

    def test_factory_fresh_state_statelessness_pickling_and_metadata(self) -> None:
        neighbors = self.lattice.neighbors
        obs_a = _make_obs(neighbors, (0, 1, 12, 5), (3, 11, 12, 13))
        obs_b = _make_obs(neighbors, (0, 11, 12, 5), (3, 11, 12, 13))
        t_progress = RewardTransition(
            previous=obs_a,
            action=0,
            current=obs_b,
            terminated=False,
            truncated=False,
            info=MappingProxyType(
                {
                    "event": "exchange",
                    "success": False,
                    "distance_delta": -1,
                    "occupancy_delta": 1,
                    "step_exposure": 2,
                }
            ),
        )
        t_damage = RewardTransition(
            previous=obs_b,
            action=1,
            current=obs_b,
            terminated=True,
            truncated=False,
            info=MappingProxyType(
                {
                    "event": "damage",
                    "success": False,
                    "distance_delta": 0,
                    "occupancy_delta": 0,
                    "step_exposure": 3,
                }
            ),
        )

        for name in REWARD_NAMES:
            fn1 = get_reward_fn(name)
            fn2 = get_reward_fn(name)
            self.assertIsNot(fn1, fn2)
            if hasattr(fn1, "weights"):
                self.assertIsNot(fn1.weights, fn2.weights)

            # Statelessness across repeated interleaved calls.
            first_p = fn1(t_progress)
            first_d = fn1(t_damage)
            self.assertEqual(fn1(t_progress), first_p)
            self.assertEqual(fn1(t_damage), first_d)
            self.assertEqual(fn2(t_progress), first_p)
            self.assertEqual(fn2(t_damage), first_d)

            # Picklability for multiprocessing spawn workers.
            restored = pickle.loads(pickle.dumps(fn1))
            self.assertEqual(restored(t_progress), first_p)
            self.assertEqual(restored(t_damage), first_d)

            # Fresh defensive copies for weights and metadata.
            weights = get_reward_weights(name)
            original_weights = dict(weights)
            weights["tampered"] = 123.0
            self.assertEqual(get_reward_weights(name), original_weights)

            spec = get_reward_spec(name)
            self.assertEqual(spec["name"], name)
            self.assertTrue(spec["description"])
            self.assertEqual(spec["weights"], original_weights)
            spec["weights"]["tampered"] = 999.0
            self.assertEqual(get_reward_spec(name)["weights"], original_weights)

        specs = all_reward_specs()
        self.assertEqual(tuple(specs.keys()), REWARD_NAMES)
        json.dumps(specs)  # Must be JSON-serializable.

        for bad_name in ("unknown", "", "SHAPED", None):
            with self.assertRaises(ValueError):
                get_reward_fn(bad_name)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                get_reward_weights(bad_name)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                get_reward_spec(bad_name)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            ShapedRewardWeights(damage=-1.0)
        with self.assertRaises(ValueError):
            ShapedRewardWeights(exposure=float("nan"))

    def test_contract_integration_and_real_completion_event(self) -> None:
        """Verify seamless integration with y_lab.contract and a real hybrid completion transition."""
        cfg = load_config()
        self.assertEqual(build_design("y"), Y_DESIGN)
        self.assertEqual(build_design("y-risk"), Y_RISK_DESIGN)
        self.assertEqual(build_settings(cfg), SWARM_SETTINGS)

        configured_rewards = {r for rewards_list in cfg["models"].values() for r in rewards_list}
        self.assertEqual(configured_rewards, set(REWARD_NAMES))

        observed_completion = False
        with (
            make_env("y", reward_fn=get_reward_fn("shaped"), cfg=cfg) as env_shaped,
            make_env("y", reward_fn=get_reward_fn("sparse"), cfg=cfg) as env_sparse,
            make_env("y", reward_fn=get_reward_fn("damage8"), cfg=cfg) as env_damage8,
        ):
            for seed in (101, 211, 307):
                obs_sh, _ = env_shaped.reset(seed=seed)
                obs_sp, _ = env_sparse.reset(seed=seed)
                obs_d8, _ = env_damage8.reset(seed=seed)
                _assert_obs_equal(self, obs_sh, obs_sp)
                _assert_obs_equal(self, obs_sh, obs_d8)

                for _ in range(SWARM_SETTINGS.actions):
                    action = fixed_two(obs_sh)
                    obs_sh, r_sh, term_sh, trunc_sh, info_sh = env_shaped.step(action)
                    obs_sp, r_sp, term_sp, trunc_sp, info_sp = env_sparse.step(action)
                    obs_d8, r_d8, term_d8, trunc_d8, info_d8 = env_damage8.step(action)

                    self.assertEqual((term_sh, trunc_sh), (term_sp, trunc_sp))
                    self.assertEqual((term_sh, trunc_sh), (term_d8, trunc_d8))
                    _assert_obs_equal(self, obs_sh, obs_sp)
                    _assert_obs_equal(self, obs_sh, obs_d8)
                    _assert_info_equal_excluding_rewards(self, info_sh, info_sp)
                    _assert_info_equal_excluding_rewards(self, info_sh, info_d8)

                    if info_sh["success"]:
                        observed_completion = True
                        self.assertTrue(term_sh)
                        self.assertFalse(trunc_sh)
                        self.assertEqual(r_sp, 1.0)
                        self.assertAlmostEqual(info_sh["reward_terms"]["completion"], 6.0, places=12)
                        self.assertAlmostEqual(info_d8["reward_terms"]["completion"], 6.0, places=12)
                        self.assertAlmostEqual(r_d8, r_sh, places=12)
                        break
                    if term_sh or trunc_sh:
                        break
                if observed_completion:
                    break

        self.assertTrue(observed_completion, "Expected at least one real hybrid completion with fixed_two on y")


if __name__ == "__main__":
    unittest.main()
