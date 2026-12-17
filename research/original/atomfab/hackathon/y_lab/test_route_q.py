"""Unit tests for `y_lab.route_q` (`RouteQAgent` and `train_agent`).

Run with:
    JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=atomfab/hackathon \
    atomfab/.venv/bin/python -m unittest y_lab.test_route_q -v
"""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from atomfab_gym import (
    FabricationEnv,
    decode_action,
    encode_action,
    legal_actions,
    silicon_sites,
)
from y_lab import contract
from y_lab.route_q import (
    AGENT_CLASS,
    DEFAULT_ALPHA,
    DEFAULT_EPSILON,
    DEFAULT_GAMMA,
    ROUTE_GREEDY,
    ROUTE_PLANNER,
    RouteQAgent,
    extract_route_state,
    train_agent,
)


def _make_one_exposure_obs(obs: dict[str, Any]) -> dict[str, Any]:
    low = copy.deepcopy(obs)
    low["budget"] = np.array([max(1, int(low["budget"][0])), 1], dtype=np.int32)
    mask = low["action_mask"].copy()
    for a in np.flatnonzero(mask):
        _, _, dose = decode_action(int(a))
        if dose > 1:
            mask[a] = 0
    low["action_mask"] = mask
    return low


def _make_permuted_slot_obs(obs: dict[str, Any]) -> dict[str, Any]:
    perm = copy.deepcopy(obs)
    sites = np.flatnonzero(perm["si_at_site"].astype(bool))
    old_order = list(silicon_sites(obs))
    atom_ids = perm["atom_at_site"].copy()
    atom_ids[sites] = atom_ids[sites][::-1].copy()
    perm["atom_at_site"] = atom_ids
    new_order = list(silicon_sites(perm))
    assert new_order != old_order

    new_slot_of_site = {site: idx for idx, site in enumerate(new_order)}
    new_mask = np.zeros_like(perm["action_mask"])
    for a in np.flatnonzero(obs["action_mask"]):
        old_slot, direction, dose = decode_action(int(a))
        origin = old_order[old_slot]
        new_mask[encode_action(new_slot_of_site[origin], direction, dose)] = 1
    perm["action_mask"] = new_mask
    return perm


def _sample_agree_and_disagree_observations() -> tuple[dict[str, Any], dict[str, Any]]:
    """Find one real observation where Greedy == Planner and one where Greedy != Planner."""
    design = contract.build_design("y-risk")
    settings = contract.build_settings()
    agree_obs = None
    disagree_obs = None
    with FabricationEnv(design, settings, manual=False, backend="fast") as env:
        for seed in range(1, 200):
            obs, _ = env.reset(seed=seed)
            for _ in range(4):
                info = extract_route_state(obs)
                if info["proposals_identical"] and agree_obs is None:
                    agree_obs = copy.deepcopy(obs)
                elif not info["proposals_identical"] and disagree_obs is None:
                    disagree_obs = copy.deepcopy(obs)
                if agree_obs is not None and disagree_obs is not None:
                    return agree_obs, disagree_obs
                obs, _, terminated, truncated, _ = env.step(contract.fixed_two(obs))
                if terminated or truncated:
                    break
    raise RuntimeError("Could not find both agree and disagree observations in fast env")


class _ScriptedEnv:
    """Minimal deterministic env for verifying exact TD updates, resets, and step counts."""

    def __init__(self, transitions: list[tuple[dict[str, Any], float, bool, bool]]):
        # transitions[i] = (next_obs, reward, terminated, truncated)
        self._transitions = transitions
        self._initial_obs = transitions[0][0]
        self.reset_calls = 0
        self.reset_seeds: list[int | None] = []
        self.step_calls = 0
        self.actions: list[int] = []
        self._cursor = 0

    def reset(self, *, seed: int | None = None):
        self.reset_calls += 1
        self.reset_seeds.append(seed)
        idx = min(self._cursor, len(self._transitions) - 1)
        return copy.deepcopy(self._transitions[idx][0]), {}

    def step(self, action: int):
        self.actions.append(int(action))
        self.step_calls += 1
        _, reward, terminated, truncated = self._transitions[self._cursor]
        self._cursor = min(self._cursor + 1, len(self._transitions) - 1)
        next_obs = copy.deepcopy(self._transitions[self._cursor][0])
        return next_obs, reward, terminated, truncated, {}


class _SpyEnv:
    """Lightweight spy wrapper tracking reset/step contract adherence."""

    def __init__(self, env: FabricationEnv):
        self._env = env
        self.reset_calls = 0
        self.reset_seeds: list[int | None] = []
        self.step_calls = 0
        self.stepped_after_done = 0
        self.illegal_actions: list[int] = []
        self._needs_reset = True
        self._last_obs: dict[str, Any] | None = None
        self.samples: list[dict[str, Any]] = []

    def reset(self, *, seed: int | None = None):
        obs, info = self._env.reset(seed=seed)
        self.reset_calls += 1
        self.reset_seeds.append(seed)
        self._needs_reset = False
        self._last_obs = obs
        if len(self.samples) < 12:
            self.samples.append(copy.deepcopy(obs))
        return obs, info

    def step(self, action: int):
        if self._needs_reset:
            self.stepped_after_done += 1
        if self._last_obs is not None and int(action) not in legal_actions(self._last_obs):
            self.illegal_actions.append(int(action))
        obs, reward, terminated, truncated, info = self._env.step(action)
        self.step_calls += 1
        self._last_obs = obs
        if terminated or truncated:
            self._needs_reset = True
        elif len(self.samples) < 12:
            self.samples.append(copy.deepcopy(obs))
        return obs, reward, terminated, truncated, info


class TestRouteQAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agree_obs, cls.disagree_obs = _sample_agree_and_disagree_observations()

    def test_exports_and_default_hyperparameters(self) -> None:
        self.assertIs(AGENT_CLASS, RouteQAgent)
        self.assertAlmostEqual(DEFAULT_ALPHA, 0.2)
        self.assertAlmostEqual(DEFAULT_GAMMA, 0.95)
        self.assertAlmostEqual(DEFAULT_EPSILON, 0.25)

        agent = RouteQAgent()
        diag = agent.diagnostics()
        self.assertEqual(diag["hyperparameters"], {"alpha": 0.2, "gamma": 0.95, "epsilon": 0.25})
        self.assertEqual(diag["state_count"], 0)
        self.assertEqual(diag["calls"], 0)

    def test_identical_proposals_treated_as_single_action(self) -> None:
        agree_info = extract_route_state(self.agree_obs)
        disagree_info = extract_route_state(self.disagree_obs)

        self.assertTrue(agree_info["proposals_identical"])
        self.assertEqual(len(agree_info["candidates"]), 1)
        self.assertTrue(agree_info["state_key"].startswith("agree=1|"))
        self.assertEqual(agree_info["candidates"][0], contract.fixed_two(self.agree_obs))
        self.assertEqual(agree_info["candidates"][0], contract.planner_two(self.agree_obs))

        self.assertFalse(disagree_info["proposals_identical"])
        self.assertEqual(len(disagree_info["candidates"]), 2)
        self.assertTrue(disagree_info["state_key"].startswith("agree=0|"))
        self.assertEqual(
            disagree_info["candidates"],
            (contract.fixed_two(self.disagree_obs), contract.planner_two(self.disagree_obs)),
        )

        # Reject spurious 2-action Q vector on an agree=1 state
        with self.assertRaises(ValueError):
            RouteQAgent(q={agree_info["state_key"]: [0.1, 0.2]})

        # Reject 1-action Q vector on a disagree state
        with self.assertRaises(ValueError):
            RouteQAgent(q={disagree_info["state_key"]: [0.1]})

        # Training creates length-1 arrays for agree states and length-2 for disagree states
        design = contract.build_design("y-risk")
        settings = contract.build_settings()
        with FabricationEnv(design, settings, manual=False, backend="fast") as env:
            agent = train_agent(env, seed=101, steps=128)

        self.assertGreater(len(agent.q), 0)
        agree_count = 0
        disagree_count = 0
        for key, vals in agent.q.items():
            self.assertTrue(np.isfinite(vals).all())
            if key.startswith("agree=1|"):
                self.assertEqual(vals.shape, (1,))
                agree_count += 1
            elif key.startswith("agree=0|"):
                self.assertEqual(vals.shape, (2,))
                disagree_count += 1
            else:
                self.fail(f"Unexpected state key prefix: {key!r}")
        self.assertGreater(agree_count, 0)
        self.assertGreater(disagree_count, 0)

    def test_diagnostics_disagreement_planner_greedy_and_identical_counts(self) -> None:
        agree_info = extract_route_state(self.agree_obs)
        disagree_info = extract_route_state(self.disagree_obs)

        # Create a second distinct disagreement state by lowering budget into <=3 / <=6 bin
        low_disagree_obs = copy.deepcopy(self.disagree_obs)
        low_disagree_obs["budget"] = np.array([2, 4], dtype=np.int32)
        low_disagree_info = extract_route_state(low_disagree_obs)
        self.assertFalse(low_disagree_info["proposals_identical"])
        self.assertNotEqual(low_disagree_info["state_key"], disagree_info["state_key"])

        agent = RouteQAgent(
            q={
                agree_info["state_key"]: [1.5],
                disagree_info["state_key"]: [0.2, 0.9],  # favors planner
                low_disagree_info["state_key"]: [0.8, 0.3],  # favors greedy
            }
        )

        # 1. Identical proposal (seen)
        a_agree = agent(self.agree_obs)
        self.assertEqual(a_agree, contract.fixed_two(self.agree_obs))

        # 2. Disagreement favoring planner (seen)
        a_plan = agent(self.disagree_obs)
        self.assertEqual(a_plan, contract.planner_two(self.disagree_obs))

        # 3. Disagreement favoring greedy (seen)
        a_greedy = agent(low_disagree_obs)
        self.assertEqual(a_greedy, contract.fixed_two(low_disagree_obs))

        # 4. Episode reset hook must NOT wipe cumulative diagnostics
        agent.reset()

        # 5. Unseen disagreement state (falls back to fixed_two, counts as greedy & fallback)
        unseen_disagree = copy.deepcopy(self.disagree_obs)
        unseen_disagree["budget"] = np.array([2, 20], dtype=np.int32)
        a_fb = agent(unseen_disagree)
        self.assertEqual(a_fb, contract.fixed_two(unseen_disagree))

        diag = agent.diagnostics()
        self.assertEqual(diag["calls"], 4)
        self.assertEqual(diag["episodes"], 1)
        self.assertEqual(diag["identical_proposal_steps"], 1)
        self.assertEqual(diag["disagreement_steps"], 3)
        self.assertEqual(diag["planner_choices"], 1)
        self.assertEqual(diag["greedy_choices"], 2)
        self.assertEqual(diag["fallbacks"], 1)
        self.assertEqual(diag["calls"], diag["identical_proposal_steps"] + diag["disagreement_steps"])
        self.assertEqual(diag["disagreement_steps"], diag["planner_choices"] + diag["greedy_choices"])
        self.assertAlmostEqual(diag["planner_choice_rate"], 1.0 / 3.0)
        self.assertEqual(diag["state_count"], 3)

        # Explicit reset_diagnostics zeros counters
        agent.reset_diagnostics()
        diag_zero = agent.diagnostics()
        self.assertEqual(diag_zero["calls"], 0)
        self.assertEqual(diag_zero["disagreement_steps"], 0)
        self.assertEqual(diag_zero["planner_choices"], 0)
        self.assertEqual(diag_zero["fallbacks"], 0)
        self.assertEqual(diag_zero["state_count"], 3)

    def test_unseen_state_fallback_to_fixed_two(self) -> None:
        empty_agent = RouteQAgent()
        for idx, obs in enumerate((self.agree_obs, self.disagree_obs), start=1):
            exp = empty_agent.explain_decision(obs)
            self.assertTrue(exp["used_fallback"])
            self.assertFalse(exp["state_seen"])
            self.assertEqual(exp["chosen_route"], "fallback_fixed_two")
            self.assertEqual(exp["chosen_action"], contract.fixed_two(obs))
            # explain_decision must not mutate diagnostics
            self.assertEqual(empty_agent.diagnostics()["calls"], idx - 1)
            self.assertEqual(empty_agent.diagnostics()["fallbacks"], idx - 1)

            act = empty_agent(obs)
            self.assertEqual(act, contract.fixed_two(obs))
            self.assertIn(act, legal_actions(obs))
            self.assertEqual(empty_agent.diagnostics()["fallbacks"], idx)

    def test_legal_actions_dose_rule_budget1_and_permuted_slots(self) -> None:
        design = contract.build_design("y-risk")
        settings = contract.build_settings()
        with FabricationEnv(design, settings, manual=False, backend="fast") as env:
            agent = train_agent(env, seed=211, steps=96)
            for seed in (101, 211, 307):
                obs, _ = env.reset(seed=seed)
                # Standard budget -> dose == 2
                act = agent(obs)
                self.assertIn(act, legal_actions(obs))
                self.assertIn(act, (contract.fixed_two(obs), contract.planner_two(obs)))
                self.assertEqual(decode_action(act)[2], 2)

                # budget[1] == 1 -> dose == 1
                low = _make_one_exposure_obs(obs)
                act_low = agent(low)
                self.assertIn(act_low, legal_actions(low))
                self.assertIn(act_low, (contract.fixed_two(low), contract.planner_two(low)))
                self.assertEqual(decode_action(act_low)[2], 1)

                # Permuted persistent silicon_sites order
                perm = _make_permuted_slot_obs(obs)
                act_perm = agent(perm)
                self.assertIn(act_perm, legal_actions(perm))
                self.assertIn(act_perm, (contract.fixed_two(perm), contract.planner_two(perm)))
                self.assertEqual(decode_action(act_perm)[2], 2)

    def test_state_binning_boundaries(self) -> None:
        obs = copy.deepcopy(self.disagree_obs)
        # Actions <=3 vs >3; Exposure <=6 vs >6
        obs["budget"] = np.array([3, 6], dtype=np.int32)
        f_low = extract_route_state(obs)["features"]
        self.assertEqual(f_low["remaining_actions_bin"], "<=3")
        self.assertEqual(f_low["remaining_exposure_bin"], "<=6")

        obs["budget"] = np.array([4, 7], dtype=np.int32)
        f_high = extract_route_state(obs)["features"]
        self.assertEqual(f_high["remaining_actions_bin"], ">3")
        self.assertEqual(f_high["remaining_exposure_bin"], ">6")

        # Unfilled targets: 1 / 2 / >=3
        targets = np.flatnonzero(obs["target_si"][0])
        non_targets = [i for i in range(len(obs["si_at_site"])) if i not in set(targets) and not obs["protected"][i]]
        for unfilled_expected, bin_expected in ((1, "1"), (2, "2"), (3, ">=3")):
            test_obs = copy.deepcopy(obs)
            si = np.zeros_like(test_obs["si_at_site"])
            filled_targets = list(targets[: len(targets) - unfilled_expected])
            other_sites = non_targets[:unfilled_expected]
            for s in filled_targets + other_sites:
                si[s] = 1
            test_obs["si_at_site"] = si
            # Reassign atom_at_site so silicon_sites(test_obs) matches occupied sites
            atom_ids = np.arange(len(si), dtype=np.int32) + 100
            for slot_idx, s in enumerate(filled_targets + other_sites):
                atom_ids[s] = slot_idx
            test_obs["atom_at_site"] = atom_ids
            # Recompute action_mask for the synthetic placement
            mask = np.zeros_like(test_obs["action_mask"])
            si_order = silicon_sites(test_obs)
            for slot_idx, origin in enumerate(si_order):
                for direction, nb in enumerate(test_obs["neighbors"][origin]):
                    if not test_obs["protected"][nb] and not test_obs["si_at_site"][nb]:
                        for dose in (1, 2, 3):
                            mask[encode_action(slot_idx, direction, dose)] = 1
            test_obs["action_mask"] = mask
            feats = extract_route_state(test_obs)["features"]
            self.assertEqual(feats["unfilled_targets"], unfilled_expected)
            self.assertEqual(feats["unfilled_targets_bin"], bin_expected)

    def test_zero_bootstrap_on_terminated_and_truncated_and_single_action_bootstrap(self) -> None:
        agree_key = extract_route_state(self.agree_obs)["state_key"]
        disagree_key = extract_route_state(self.disagree_obs)["state_key"]

        # 1. Terminated=True must NOT bootstrap from next_obs (even if next_obs has positive Q)
        # Step 0: agree_obs -> agree_obs, reward=10.0, done=True -> Q[agree][0] = 0.2 * 10 = 2.0
        # Step 1: disagree_obs -> agree_obs, reward=1.0, terminated=True -> must be 0.2 * 1.0 = 0.2 (no gamma*2.0!)
        env_term = _ScriptedEnv(
            [
                (self.agree_obs, 10.0, True, False),
                (self.disagree_obs, 1.0, True, False),
                (self.agree_obs, 0.0, False, False),
            ]
        )
        agent_term = train_agent(env_term, seed=7, steps=2, alpha=0.2, gamma=0.95, epsilon=0.0)
        self.assertEqual(env_term.step_calls, 2)
        self.assertAlmostEqual(float(agent_term.q[agree_key][0]), 2.0, places=9)
        self.assertAlmostEqual(float(agent_term.q[disagree_key][ROUTE_GREEDY]), 0.2, places=9)

        # 2. Truncated=True must NOT bootstrap either
        env_trunc = _ScriptedEnv(
            [
                (self.agree_obs, 10.0, True, False),
                (self.disagree_obs, 1.0, False, True),
                (self.agree_obs, 0.0, False, False),
            ]
        )
        agent_trunc = train_agent(env_trunc, seed=7, steps=2, alpha=0.2, gamma=0.95, epsilon=0.0)
        self.assertAlmostEqual(float(agent_trunc.q[disagree_key][ROUTE_GREEDY]), 0.2, places=9)

        # 3. Non-terminal transition into agree_obs MUST bootstrap from its single-action Q-value
        # Step 0: agree_obs -> reward=10.0, terminated=True -> Q[agree][0] = 2.0
        # Step 1: disagree_obs -> agree_obs, reward=1.0, terminated=False, truncated=False
        #         target = 1.0 + 0.95 * 2.0 = 2.9 -> Q[disagree][0] = 0.2 * 2.9 = 0.58
        env_boot = _ScriptedEnv(
            [
                (self.agree_obs, 10.0, True, False),
                (self.disagree_obs, 1.0, False, False),
                (self.agree_obs, 0.0, True, False),
            ]
        )
        agent_boot = train_agent(env_boot, seed=7, steps=2, alpha=0.2, gamma=0.95, epsilon=0.0)
        self.assertAlmostEqual(float(agent_boot.q[agree_key][0]), 2.0, places=9)
        self.assertAlmostEqual(float(agent_boot.q[disagree_key][ROUTE_GREEDY]), 0.58, places=9)

    def test_exact_step_counting_reset_discipline_and_save_load(self) -> None:
        design = contract.build_design("y-risk")
        settings = contract.build_settings()
        steps = 64
        with FabricationEnv(design, settings, manual=False, backend="fast") as raw_env:
            spy = _SpyEnv(raw_env)
            agent = train_agent(spy, seed=101, steps=steps)

            self.assertEqual(spy.step_calls, steps)
            self.assertGreaterEqual(spy.reset_calls, 1)
            self.assertEqual(spy.reset_seeds[0], 101)
            self.assertEqual(spy.stepped_after_done, 0)
            self.assertEqual(spy.illegal_actions, [])
            self.assertEqual(agent.training_steps, steps)

            sample_obs = list(spy.samples[:6]) + [
                self.agree_obs,
                self.disagree_obs,
                _make_one_exposure_obs(self.disagree_obs),
                _make_permuted_slot_obs(self.disagree_obs),
            ]

            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt = Path(tmpdir) / "checkpoint.json"
                agent.save(ckpt)
                self.assertTrue(ckpt.is_file())

                # Verify JSON finite and reload exact match via contract helper
                reload_info = contract.verify_agent_reload("route_q", agent, ckpt, sample_obs)
                self.assertTrue(reload_info["reload_verified"])

                reloaded = RouteQAgent.load(ckpt)
                self.assertEqual(set(reloaded.q.keys()), set(agent.q.keys()))
                for key in agent.q:
                    np.testing.assert_allclose(reloaded.q[key], agent.q[key], rtol=0.0, atol=0.0)
                self.assertEqual(reloaded.diagnostics()["hyperparameters"], agent.diagnostics()["hyperparameters"])
                self.assertEqual(reloaded.training_steps, agent.training_steps)

            # Inference took zero extra env steps
            self.assertEqual(spy.step_calls, steps)

        # Reproducibility with same seed
        with FabricationEnv(design, settings, manual=False, backend="fast") as raw_env2:
            agent2 = train_agent(raw_env2, seed=101, steps=steps)
            self.assertEqual(set(agent2.q.keys()), set(agent.q.keys()))
            for key in agent.q:
                np.testing.assert_allclose(agent2.q[key], agent.q[key], rtol=0.0, atol=0.0)

    def test_nonfinite_guards(self) -> None:
        agree_key = extract_route_state(self.agree_obs)["state_key"]
        with self.assertRaises(ValueError):
            RouteQAgent(q={agree_key: [float("nan")]})
        with self.assertRaises(ValueError):
            RouteQAgent(q={agree_key: [float("inf")]})

        env_nan = _ScriptedEnv([(self.agree_obs, float("nan"), True, False)])
        with self.assertRaises(ValueError):
            train_agent(env_nan, seed=1, steps=1)

    def test_explain_decision_structure_and_consistency(self) -> None:
        agree_key = extract_route_state(self.agree_obs)["state_key"]
        disagree_key = extract_route_state(self.disagree_obs)["state_key"]
        agent = RouteQAgent(
            q={
                agree_key: [2.5],
                disagree_key: [0.4, 1.8],
            }
        )

        for obs, expected_route in (
            (self.agree_obs, "agreed"),
            (self.disagree_obs, "planner"),
        ):
            before = agent.diagnostics()["calls"]
            exp = agent.explain_decision(obs)
            after = agent.diagnostics()["calls"]
            self.assertEqual(before, after, "explain_decision must not mutate diagnostics")

            # Must be cleanly JSON-serializable without NaN/Inf
            encoded = json.dumps(exp, allow_nan=False)
            self.assertIsInstance(encoded, str)

            self.assertEqual(exp["chosen_route"], expected_route)
            self.assertIn("greedy_proposal", exp)
            self.assertIn("planner_proposal", exp)
            self.assertIn("focus_sensitive", exp["greedy_proposal"])
            self.assertIn("focus_is_target", exp["greedy_proposal"])
            self.assertIn("focus_sensitive", exp["planner_proposal"])
            self.assertIn("focus_is_target", exp["planner_proposal"])
            self.assertIn("q_values", exp)
            self.assertIsInstance(exp["summary"], str)
            self.assertGreater(len(exp["summary"]), 10)

            actual_action = agent(obs)
            self.assertEqual(exp["chosen_action"], actual_action)

    def test_tiny_hybrid_sanity(self) -> None:
        """Lightweight <=16-step hybrid backend sanity check."""
        with contract.make_env("y-risk") as env:
            agent = train_agent(env, seed=71, steps=8)
            obs, _ = env.reset(seed=72)
            act = contract.assert_legal_action(obs, agent(obs))
            self.assertIn(act, (contract.fixed_two(obs), contract.planner_two(obs)))
            diag = contract.get_agent_diagnostics(agent)
            self.assertEqual(diag["training_steps"], 8)
            self.assertEqual(diag["calls"], 1)
            for vals in agent.q.values():
                self.assertTrue(all(math.isfinite(float(v)) for v in vals))
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt = Path(tmpdir) / "hybrid_route_q.json"
                agent.save(ckpt)
                info = contract.verify_agent_reload("route_q", agent, ckpt, [obs])
                self.assertTrue(info["reload_verified"])


if __name__ == "__main__":
    unittest.main()
