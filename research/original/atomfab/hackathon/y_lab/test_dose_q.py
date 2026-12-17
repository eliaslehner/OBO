"""Unit tests for y_lab.dose_q."""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atomfab_gym import (
    FabricationEnv,
    decode_action,
    encode_action,
    legal_actions,
    silicon_sites,
)
from atomfab_gym.agents.reference import baseline

from y_lab.contract import (
    MODEL_REGISTRY,
    build_design,
    build_settings,
    fixed_two,
    get_agent_diagnostics,
    load_config,
    make_env,
    train_model,
    verify_agent_reload,
)
from y_lab.dose_q import (
    AGENT_CLASS,
    DEFAULT_ALPHA,
    DEFAULT_EPSILON,
    DEFAULT_GAMMA,
    DoseQAgent,
    bucket_remaining_actions,
    bucket_remaining_exposure,
    bucket_unfilled_targets,
    classify_site_sensitivity,
    extract_state_features,
    greedy_move_and_legal_doses,
    train_agent,
)


def _make_fast_env(target_key: str = "y", **settings_overrides) -> FabricationEnv:
    cfg = load_config()
    design = build_design(target_key, cfg)
    settings_dict = dict(cfg["settings"])
    settings_dict.update(settings_overrides)
    cfg_copy = copy.deepcopy(cfg)
    cfg_copy["settings"] = settings_dict
    settings = build_settings(cfg_copy)
    return FabricationEnv(design=design, settings=settings, manual=False, backend="fast")


class _SpyEnv:
    """Wrapper recording exact step/reset counts and validating action legality."""

    def __init__(self, env: FabricationEnv) -> None:
        self._env = env
        self.reset_seeds: list[int | None] = []
        self.step_count: int = 0
        self.terminal_or_truncated_steps: int = 0
        self.reset_after_end_ok: bool = True
        self._awaiting_reset: bool = False
        self._last_obs = None

    def reset(self, *, seed: int | None = None):
        self.reset_seeds.append(seed)
        self._awaiting_reset = False
        obs, info = self._env.reset(seed=seed)
        self._last_obs = obs
        return obs, info

    def step(self, action: int):
        if self._awaiting_reset:
            self.reset_after_end_ok = False
        legal = legal_actions(self._last_obs)
        if int(action) not in legal:
            raise AssertionError(f"Illegal action {action} passed to env.step; legal={legal.tolist()}")
        self.step_count += 1
        obs, reward, terminated, truncated, info = self._env.step(int(action))
        self._last_obs = obs
        if terminated or truncated:
            self.terminal_or_truncated_steps += 1
            self._awaiting_reset = True
        return obs, reward, terminated, truncated, info


class _ControlledBootstrapEnv:
    """Deterministic wrapper yielding fixed transitions to verify TD target math."""

    def __init__(self, obs_a: dict, obs_b: dict, *, reward: float, terminated: bool, truncated: bool) -> None:
        self._obs_a = copy.deepcopy(obs_a)
        self._obs_b = copy.deepcopy(obs_b)
        self._reward = float(reward)
        self._terminated = bool(terminated)
        self._truncated = bool(truncated)
        self.step_calls = 0
        self.reset_calls = 0

    def reset(self, *, seed: int | None = None):
        self.reset_calls += 1
        return copy.deepcopy(self._obs_a), {}

    def step(self, action: int):
        self.step_calls += 1
        return copy.deepcopy(self._obs_b), self._reward, self._terminated, self._truncated, {}


class TestDoseQAgent(unittest.TestCase):
    def test_contract_exports_and_default_hyperparameters(self) -> None:
        self.assertIs(AGENT_CLASS, DoseQAgent)
        self.assertEqual(MODEL_REGISTRY["dose_q"].class_name, "DoseQAgent")
        agent = DoseQAgent()
        diag = get_agent_diagnostics(agent)
        self.assertEqual(diag["fallbacks"], 0)
        self.assertEqual(diag["calls"], 0)
        self.assertEqual(diag["state_count"], 0)
        self.assertEqual(
            diag["hyperparameters"],
            {"alpha": DEFAULT_ALPHA, "gamma": DEFAULT_GAMMA, "epsilon": DEFAULT_EPSILON},
        )
        self.assertAlmostEqual(DEFAULT_ALPHA, 0.2)
        self.assertAlmostEqual(DEFAULT_GAMMA, 0.95)
        self.assertAlmostEqual(DEFAULT_EPSILON, 0.25)

    def test_bucketing_and_sensitivity_classification(self) -> None:
        self.assertEqual(bucket_unfilled_targets(0), "0")
        self.assertEqual(bucket_unfilled_targets(1), "1")
        self.assertEqual(bucket_unfilled_targets(2), "2")
        self.assertEqual(bucket_unfilled_targets(3), ">=3")
        self.assertEqual(bucket_unfilled_targets(4), ">=3")

        self.assertEqual(bucket_remaining_actions(1), "<=3")
        self.assertEqual(bucket_remaining_actions(3), "<=3")
        self.assertEqual(bucket_remaining_actions(4), ">3")
        self.assertEqual(bucket_remaining_actions(18), ">3")

        self.assertEqual(bucket_remaining_exposure(1), "<=6")
        self.assertEqual(bucket_remaining_exposure(6), "<=6")
        self.assertEqual(bucket_remaining_exposure(7), ">6")
        self.assertEqual(bucket_remaining_exposure(32), ">6")

        with _make_fast_env("y-risk") as env:
            obs, _ = env.reset(seed=7)
            # In y-risk, sites 4 and 11 are sensitive; site 0 is ordinary.
            sens_4, rate_4 = classify_site_sensitivity(obs, 4)
            sens_11, rate_11 = classify_site_sensitivity(obs, 11)
            sens_0, rate_0 = classify_site_sensitivity(obs, 0)
            self.assertEqual(sens_4, "sensitive")
            self.assertGreater(rate_4, 0.1)
            self.assertEqual(sens_11, "sensitive")
            self.assertGreater(rate_11, 0.1)
            self.assertEqual(sens_0, "ordinary")
            self.assertLess(rate_0, 0.1)

    def test_slot_and_direction_always_match_greedy(self) -> None:
        greedy = baseline("greedy")
        with _make_fast_env("y") as env:
            agent = train_agent(env, seed=101, steps=64)

            # Test across multiple resets and mid-episode steps (where Si slots reorder).
            for eval_seed in (11, 22, 33, 44):
                obs, _ = env.reset(seed=eval_seed)
                for _ in range(8):
                    greedy_act = int(greedy(obs))
                    agent_act = int(agent(obs))
                    self.assertIn(agent_act, legal_actions(obs))
                    self.assertEqual(decode_action(agent_act)[:2], decode_action(greedy_act)[:2])
                    obs, _, terminated, truncated, _ = env.step(agent_act)
                    if terminated or truncated:
                        break

        # Also test explicit Q-values favoring each dose level 1, 2, 3 and unseen fallback.
        with _make_fast_env("y-risk") as env:
            obs, _ = env.reset(seed=19)
            _, g_slot, g_dir, _, focus_site, _ = greedy_move_and_legal_doses(obs)
            state_key = extract_state_features(obs, focus_site)["state_key"]

            for desired_dose, q_vec in (
                (1, [5.0, 1.0, -2.0]),
                (2, [1.0, 5.0, -2.0]),
                (3, [-2.0, 1.0, 5.0]),
            ):
                custom = DoseQAgent(q_table={state_key: q_vec})
                act = custom(obs)
                self.assertEqual(decode_action(act), (g_slot, g_dir, desired_dose))

    def test_one_exposure_unit_left_only_dose_one_is_legal_and_selected(self) -> None:
        with _make_fast_env("y", displacement=1, actions=4, exposure=1) as env:
            obs, _ = env.reset(seed=17)
            self.assertEqual(int(obs["budget"][1]), 1)

            _, g_slot, g_dir, _, focus_site, legal_doses = greedy_move_and_legal_doses(obs)
            self.assertEqual(legal_doses, [1])

            state_key = extract_state_features(obs, focus_site)["state_key"]
            # Even when Q-table heavily favors dose 3, only dose 1 is legal and selected.
            seen_agent = DoseQAgent(q_table={state_key: [-10.0, 50.0, 100.0]})
            act_seen = seen_agent(obs)
            self.assertIn(act_seen, legal_actions(obs))
            self.assertEqual(decode_action(act_seen), (g_slot, g_dir, 1))
            self.assertEqual(seen_agent.diagnostics()["fallbacks"], 0)

            # Unseen state with 1 exposure unit left also falls back to dose 1 via fixed_two.
            unseen_agent = DoseQAgent()
            act_unseen = unseen_agent(obs)
            self.assertIn(act_unseen, legal_actions(obs))
            self.assertEqual(decode_action(act_unseen), (g_slot, g_dir, 1))
            self.assertEqual(unseen_agent.diagnostics()["fallbacks"], 1)

    def test_unseen_state_fallback_and_diagnostics(self) -> None:
        with _make_fast_env("y") as env:
            obs1, _ = env.reset(seed=5)
            obs2, _ = env.reset(seed=6)

        agent = DoseQAgent()
        # explain_decision must not mutate diagnostic counters.
        exp_unseen = agent.explain_decision(obs1)
        self.assertTrue(exp_unseen["fallback_used"])
        self.assertIsNone(exp_unseen["q_values"])
        self.assertEqual(exp_unseen["chosen_action"], fixed_two(obs1))
        self.assertEqual(agent.diagnostics()["calls"], 0)
        self.assertEqual(agent.diagnostics()["fallbacks"], 0)

        a1 = agent(obs1)
        self.assertEqual(a1, fixed_two(obs1))
        self.assertEqual(agent.diagnostics()["calls"], 1)
        self.assertEqual(agent.diagnostics()["fallbacks"], 1)

        # Episode reset must not erase cumulative evaluation fallback counts.
        agent.reset()
        a2 = agent(obs2)
        self.assertEqual(a2, fixed_two(obs2))
        self.assertEqual(agent.diagnostics()["calls"], 2)
        self.assertEqual(agent.diagnostics()["fallbacks"], 2)

        # Seen state increments calls but not fallbacks.
        _, _, _, _, focus_site, _ = greedy_move_and_legal_doses(obs1)
        key1 = extract_state_features(obs1, focus_site)["state_key"]
        agent.q_table[key1] = np.array([0.1, 0.2, 0.9], dtype=np.float64)
        a3 = agent(obs1)
        self.assertEqual(decode_action(a3)[2], 3)
        self.assertEqual(agent.diagnostics()["calls"], 3)
        self.assertEqual(agent.diagnostics()["fallbacks"], 2)

    def test_exact_step_counting_and_reset_on_episode_end(self) -> None:
        with _make_fast_env("y", actions=4, exposure=8) as base_env:
            spy = _SpyEnv(base_env)
            target_steps = 37
            agent = train_agent(spy, seed=101, steps=target_steps)

            self.assertEqual(spy.step_count, target_steps)
            self.assertEqual(agent.training_steps, target_steps)
            self.assertTrue(spy.reset_after_end_ok)
            self.assertEqual(spy.reset_seeds[0], 101)
            self.assertTrue(all(s is None for s in spy.reset_seeds[1:]))
            self.assertEqual(len(spy.reset_seeds), 1 + spy.terminal_or_truncated_steps)
            self.assertEqual(agent.training_episodes, spy.terminal_or_truncated_steps)
            self.assertGreater(spy.terminal_or_truncated_steps, 0)

    def test_zero_future_q_on_terminated_and_truncated(self) -> None:
        with _make_fast_env("y") as env:
            obs_a, _ = env.reset(seed=10)

        _, _, _, _, focus_a, _ = greedy_move_and_legal_doses(obs_a)
        state_a = extract_state_features(obs_a, focus_a)["state_key"]

        # Verify terminated=True sets future Q to 0.0 (no bootstrapping across episode end),
        # even when next_obs has the exact same seen state_a with a positive Q-value.
        env_term = _ControlledBootstrapEnv(obs_a, obs_a, reward=1.5, terminated=True, truncated=False)
        agent_term = train_agent(env_term, seed=0, steps=2, alpha=0.5, gamma=0.95, epsilon=0.0)
        # Step 1: unseen state_a -> fixed_two chooses dose 2 -> Q = 0 + 0.5*(1.5 - 0) = 0.75
        # Step 2: state_a seen (dose 2 has 0.75) -> Q = 0.75 + 0.5*(1.5 - 0.75) = 1.125
        self.assertAlmostEqual(float(agent_term.q_table[state_a][1]), 1.125, places=12)

        # Verify truncated=True sets future Q to 0.0.
        env_trunc = _ControlledBootstrapEnv(obs_a, obs_a, reward=1.5, terminated=False, truncated=True)
        agent_trunc = train_agent(env_trunc, seed=0, steps=2, alpha=0.5, gamma=0.95, epsilon=0.0)
        self.assertAlmostEqual(float(agent_trunc.q_table[state_a][1]), 1.125, places=12)

        # Contrast with non-terminal step on identical state_a -> state_a where bootstrapping DOES occur.
        env_cont = _ControlledBootstrapEnv(obs_a, obs_a, reward=1.5, terminated=False, truncated=False)
        agent_cont = train_agent(env_cont, seed=0, steps=2, alpha=0.5, gamma=0.95, epsilon=0.0)
        # Step 1: state_a unseen before update -> next_q is None (0.0) -> Q = 0.75
        # Step 2: state_a seen -> future_q = 0.75 -> target = 1.5 + 0.95*0.75 = 2.2125
        #         Q = 0.75 + 0.5*(2.2125 - 0.75) = 1.48125
        self.assertAlmostEqual(float(agent_cont.q_table[state_a][1]), 1.48125, places=12)

    def test_finite_q_save_load_reload_verification_and_explain(self) -> None:
        with _make_fast_env("y") as env:
            agent = train_model("dose_q", env, seed=101, steps=96)

            self.assertGreater(len(agent.q_table), 0)
            for state_key, q_vals in agent.q_table.items():
                self.assertEqual(q_vals.shape, (3,))
                self.assertTrue(np.isfinite(q_vals).all(), f"Nonfinite Q-values in {state_key}")

            sample_obs = []
            for s in (201, 202, 203, 204):
                obs, _ = env.reset(seed=s)
                sample_obs.append(copy.deepcopy(obs))
                act = agent(obs)
                obs_next, _, done, trunc, _ = env.step(act)
                if not (done or trunc):
                    sample_obs.append(copy.deepcopy(obs_next))

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "checkpoint.json"
            saved_path = agent.save(ckpt)
            self.assertEqual(saved_path, ckpt)

            # Verify JSON portability and no NaN/Inf.
            raw = json.loads(ckpt.read_text(encoding="utf-8"))
            self.assertEqual(raw["format"], "y-lab-dose-q-v1")
            self.assertEqual(raw["training_steps"], 96)

            verification = verify_agent_reload("dose_q", agent, ckpt, sample_obs)
            self.assertTrue(verification["reload_verified"])
            self.assertEqual(verification["checked_observations"], len(sample_obs))

            reloaded = DoseQAgent.load(ckpt)
            for obs in sample_obs:
                exp_orig = agent.explain_decision(obs)
                exp_reloaded = reloaded.explain_decision(obs)
                self.assertEqual(exp_orig, exp_reloaded)
                self.assertEqual(exp_reloaded["chosen_action"], reloaded(obs))
                # Ensure explanation is cleanly JSON-serializable with allow_nan=False.
                serialized = json.dumps(exp_reloaded, allow_nan=False)
                self.assertIn("focus_site", serialized)
                self.assertIn("state_key", serialized)
                self.assertIn("sensitivity", serialized)
                self.assertIn("chosen_dose", serialized)
                self.assertIn("fallback_used", serialized)
                if exp_reloaded["q_values"] is not None:
                    for val in exp_reloaded["q_values"].values():
                        self.assertTrue(math.isfinite(val))

    def test_persistent_silicon_slot_order_used_for_focus_site(self) -> None:
        """Ensure focus_site is derived from `silicon_sites(obs)[slot]`, not sorted site index."""
        with _make_fast_env("y") as env:
            obs, _ = env.reset(seed=31)
            # Reassign persistent atom IDs among occupied Si sites in reverse order.
            si_positions = np.flatnonzero(obs["si_at_site"])
            obs_reordered = copy.deepcopy(obs)
            obs_reordered["atom_at_site"] = obs["atom_at_site"].copy()
            obs_reordered["atom_at_site"][si_positions] = obs["atom_at_site"][si_positions[::-1]]

            slots = silicon_sites(obs_reordered)
            self.assertFalse(np.array_equal(slots, np.sort(si_positions)))

            _, slot, neighbor, origin_site, focus_site, _ = greedy_move_and_legal_doses(obs_reordered)
            self.assertEqual(origin_site, int(slots[slot]))
            self.assertEqual(focus_site, int(obs_reordered["neighbors"][origin_site, neighbor]))

    def test_tiny_hybrid_backend_sanity(self) -> None:
        """Tiny <=16-step hybrid backend sanity check and reload verification."""
        with make_env("y") as env:
            agent = train_agent(env, seed=71, steps=8)
            self.assertEqual(agent.training_steps, 8)
            obs, _ = env.reset(seed=72)
            sample_obs = [copy.deepcopy(obs)]
            act = agent(obs)
            self.assertIn(act, legal_actions(obs))
            next_obs, _, done, trunc, _ = env.step(act)
            if not (done or trunc):
                sample_obs.append(copy.deepcopy(next_obs))

            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt = Path(tmpdir) / "hybrid_ckpt.json"
                agent.save(ckpt)
                res = verify_agent_reload("dose_q", agent, ckpt, sample_obs)
                self.assertTrue(res["reload_verified"])


if __name__ == "__main__":
    unittest.main()
