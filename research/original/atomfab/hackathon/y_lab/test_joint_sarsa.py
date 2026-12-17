"""Unit tests for y_lab.joint_sarsa (linear on-policy SARSA over all legal joint commands)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from atomfab_gym import (
    FabricationEnv,
    decode_action,
    encode_action,
    legal_actions,
    silicon_sites,
)

from y_lab.contract import (
    AgentProtocol,
    build_design,
    build_settings,
    get_agent_diagnostics,
    load_agent,
    make_env,
    resolve_agent_class,
    train_model,
    verify_agent_reload,
)
from y_lab.joint_sarsa import (
    AGENT_CLASS,
    CHECKPOINT_FORMAT,
    DEFAULT_ALPHA,
    DEFAULT_EPSILON,
    DEFAULT_GAMMA,
    FEATURE_NAMES,
    JointSarsaAgent,
    NUM_FEATURES,
    extract_legal_features,
    feature_vector,
    train_agent,
)
from y_lab.rewards import get_reward_fn


def _make_fast_env(target_key: str = "y", reward_name: str = "shaped") -> FabricationEnv:
    design = build_design(target_key)
    settings = build_settings()
    return FabricationEnv(
        design=design,
        settings=settings,
        manual=False,
        reward_fn=get_reward_fn(reward_name),
        backend="fast",
    )


def _clone_obs(obs: dict) -> dict:
    return {k: np.array(v, copy=True) for k, v in obs.items()}


class _StepCountingWrapper:
    """Thin env proxy counting exact reset/step invocations without altering dynamics."""

    def __init__(self, env: FabricationEnv) -> None:
        self._env = env
        self.reset_calls = 0
        self.step_calls = 0
        self.executed_actions: list[int] = []

    def reset(self, *, seed: int | None = None):
        self.reset_calls += 1
        return self._env.reset(seed=seed)

    def step(self, action: int):
        self.step_calls += 1
        self.executed_actions.append(int(action))
        return self._env.step(action)


class _ScriptedEnv:
    """Deterministic scripted environment for exact white-box SARSA update verification."""

    def __init__(self, observations: list[dict], transitions: list[tuple[float, bool, bool]]) -> None:
        self._observations = observations
        self._transitions = transitions
        self.reset_calls = 0
        self.step_calls = 0
        self.actions: list[int] = []
        self._idx = 0

    def reset(self, *, seed: int | None = None):
        self.reset_calls += 1
        self._idx = 0
        return _clone_obs(self._observations[0]), {}

    def step(self, action: int):
        self.step_calls += 1
        self.actions.append(int(action))
        reward, terminated, truncated = self._transitions[self._idx]
        self._idx += 1
        next_obs = _clone_obs(self._observations[min(self._idx, len(self._observations) - 1)])
        return next_obs, float(reward), bool(terminated), bool(truncated), {}


class TestJointSarsaAgent(unittest.TestCase):
    """Comprehensive unit tests covering mask legality, SARSA math, stability, I/O, and explanations."""

    def test_contract_interface_and_registry(self) -> None:
        self.assertIs(AGENT_CLASS, JointSarsaAgent)
        self.assertIs(resolve_agent_class("joint_sarsa"), JointSarsaAgent)

        agent = JointSarsaAgent()
        self.assertIsInstance(agent, AgentProtocol)
        self.assertEqual(agent.alpha, DEFAULT_ALPHA)
        self.assertEqual(agent.gamma, DEFAULT_GAMMA)
        self.assertEqual(agent.epsilon, DEFAULT_EPSILON)
        self.assertAlmostEqual(agent.alpha, 0.02)
        self.assertAlmostEqual(agent.gamma, 0.95)
        self.assertAlmostEqual(agent.epsilon, 0.25)
        self.assertEqual(len(agent.weights), NUM_FEATURES)
        self.assertEqual(len(FEATURE_NAMES), NUM_FEATURES)

        with _make_fast_env("y", "shaped") as env:
            with self.assertRaises(ValueError):
                train_agent(env, seed=101, steps=0)
            with self.assertRaises(ValueError):
                train_agent(env, seed=101, steps=True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                train_agent(env, seed=-1, steps=4)

    def test_action_mask_strictly_respected_all_36_commands(self) -> None:
        """Mask must be enforced across all 36 commands including budget[1] == 1 and singleton masks."""
        with _make_fast_env("y-risk", "shaped") as env:
            obs, _ = env.reset(seed=17)

        self.assertEqual(obs["action_mask"].shape, (36,))
        legal = legal_actions(obs)
        self.assertGreater(len(legal), 3)

        # Test adversarial weights favoring high dose, distance, or negative features.
        rng = np.random.default_rng(12345)
        weight_sets = [
            np.zeros(NUM_FEATURES, dtype=np.float64),
            np.full(NUM_FEATURES, 10.0, dtype=np.float64),
            np.full(NUM_FEATURES, -10.0, dtype=np.float64),
            rng.normal(0.0, 5.0, size=NUM_FEATURES),
        ]
        # Force strong preference for dose 3 to test budget[1] == 1 enforcement.
        dose3_weights = np.zeros(NUM_FEATURES, dtype=np.float64)
        dose3_weights[FEATURE_NAMES.index("dose_scaled")] = 100.0
        dose3_weights[FEATURE_NAMES.index("dose_is_3")] = 100.0
        weight_sets.append(dose3_weights)

        # 1. Singleton masks for every legal action across all 36 slots.
        for candidate in legal:
            masked_obs = _clone_obs(obs)
            masked_obs["action_mask"] = np.zeros(36, dtype=np.int8)
            masked_obs["action_mask"][int(candidate)] = 1
            for w in weight_sets:
                agent = JointSarsaAgent(weights=w)
                chosen = agent(masked_obs)
                self.assertIsInstance(chosen, int)
                self.assertEqual(chosen, int(candidate))

        # 2. Simulate budget[1] == 1: mask out all dose > 1 commands (only dose 1 legal).
        low_budget_obs = _clone_obs(obs)
        low_budget_obs["budget"][1] = 1
        for a in range(36):
            _, _, dose = decode_action(a)
            if dose > 1:
                low_budget_obs["action_mask"][a] = 0
        low_legal = legal_actions(low_budget_obs)
        self.assertGreater(len(low_legal), 0)
        for a in low_legal:
            self.assertEqual(decode_action(int(a))[2], 1)

        for w in weight_sets:
            agent = JointSarsaAgent(weights=w)
            chosen = agent(low_budget_obs)
            self.assertIn(chosen, low_legal)
            self.assertEqual(decode_action(chosen)[2], 1)

            # Epsilon-greedy selection must also obey the mask strictly.
            eps_rng = np.random.default_rng(7)
            for _ in range(20):
                eps_act, _, _ = agent.select_action_epsilon_greedy(low_budget_obs, rng=eps_rng, epsilon=1.0)
                self.assertIn(eps_act, low_legal)
                self.assertEqual(decode_action(eps_act)[2], 1)

        # 3. Empty mask must fail loudly rather than returning an illegal fallback.
        empty_obs = _clone_obs(obs)
        empty_obs["action_mask"][:] = 0
        with self.assertRaises(ValueError):
            JointSarsaAgent()(empty_obs)

    def test_persistent_silicon_slot_order(self) -> None:
        """Slot decoding must follow persistent silicon_sites(obs), never sorted site IDs."""
        with _make_fast_env("y", "shaped") as env:
            obs, _ = env.reset(seed=42)

        permuted_obs = _clone_obs(obs)
        si_positions = np.flatnonzero(permuted_obs["si_at_site"])
        self.assertEqual(len(si_positions), 4)
        # Reverse persistent atom IDs across the occupied Si sites so slot 0 is the highest site ID.
        reversed_ids = np.arange(len(si_positions) - 1, -1, -1, dtype=np.int32)
        permuted_obs["atom_at_site"][si_positions] = reversed_ids

        expected_sites = silicon_sites(permuted_obs)
        self.assertEqual(expected_sites[0], int(si_positions[-1]))
        self.assertEqual(expected_sites[-1], int(si_positions[0]))

        # Build a valid mask for slot 0's first eligible carbon neighbor.
        origin0 = expected_sites[0]
        neighbors0 = permuted_obs["neighbors"][origin0]
        valid_dir = None
        for d, nb in enumerate(neighbors0):
            if nb >= 0 and not permuted_obs["protected"][nb] and not permuted_obs["si_at_site"][nb]:
                valid_dir = d
                break
        self.assertIsNotNone(valid_dir)
        act = encode_action(0, int(valid_dir), 2)
        permuted_obs["action_mask"] = np.zeros(36, dtype=np.int8)
        permuted_obs["action_mask"][act] = 1

        legal, _, metadata = extract_legal_features(permuted_obs)
        self.assertEqual(legal.tolist(), [act])
        self.assertEqual(metadata[0]["origin_site"], origin0)
        self.assertEqual(metadata[0]["focus_site"], int(neighbors0[int(valid_dir)]))

        explanation = JointSarsaAgent().explain_decision(permuted_obs)
        self.assertEqual(explanation["chosen_command"]["origin_site"], origin0)

    def test_no_extra_env_steps_during_inference(self) -> None:
        """Calling agent(obs) and explain_decision(obs) must never step the simulator."""
        with _make_fast_env("y", "shaped") as raw_env:
            wrapped = _StepCountingWrapper(raw_env)
            agent = train_agent(wrapped, seed=101, steps=24)
            steps_after_train = wrapped.step_calls
            obs, _ = wrapped.reset(seed=99)

            for _ in range(5):
                act = agent(obs)
                self.assertIn(act, legal_actions(obs))
                _ = agent.explain_decision(obs)

            self.assertEqual(wrapped.step_calls, steps_after_train)

    def test_on_policy_sarsa_uses_actual_next_action_not_max(self) -> None:
        """Verify SARSA updates with Q(s', a'_actual), NOT max_a Q(s', a), and executes a'_actual next."""
        with _make_fast_env("y", "shaped") as env:
            obs0, _ = env.reset(seed=11)
            obs1, _, _, _, _ = env.step(int(legal_actions(obs0)[0]))
            obs2, _, _, _, _ = env.step(int(legal_actions(obs1)[0]))

        # Ensure obs0 and obs1 have multiple legal actions.
        legal0 = legal_actions(obs0)
        legal1 = legal_actions(obs1)
        self.assertGreater(len(legal0), 2)
        self.assertGreater(len(legal1), 2)

        # Construct a controlled 2-step episode with non-zero initial weights on a direct SARSA step
        # AND via train_agent with a seed where step 1 picks a non-greedy next action.
        # First, find a training seed for epsilon=1.0 where step 2's action is NOT greedy in obs1.
        r0 = 1.25
        r1 = -0.40
        alpha = 0.05
        gamma = 0.95

        # Run train_agent with 2 steps and epsilon=1.0 (purely exploratory behavior policy),
        # starting after a non-zero step-0 reward so weights are non-zero before obs1 is scored!
        # Wait: at step 0 with w=0, Q(obs1, a) is 0 for all a; after step 0's update, w != 0,
        # so at step 1 (transition obs1 -> obs2) Q(obs2, a) varies across actions!
        # Therefore run a 3-step episode so step 1 transitions from obs1 -> obs2 with non-zero w!
        with _make_fast_env("y", "shaped") as env:
            s0, _ = env.reset(seed=23)
            s1, _, _, _, _ = env.step(int(legal_actions(s0)[0]))
            s2, _, _, _, _ = env.step(int(legal_actions(s1)[0]))
            s3, _, _, _, _ = env.step(int(legal_actions(s2)[0]))

        # Pick a seed where the exploratory action a2 chosen at s2 is strictly suboptimal under w1.
        chosen_seed = None
        for cand_seed in range(1, 50):
            scripted = _ScriptedEnv(
                [s0, s1, s2, s3],
                transitions=[(2.5, False, False), (1.0, False, False), (0.5, True, False)],
            )
            ag = train_agent(scripted, seed=cand_seed, steps=3, alpha=alpha, gamma=gamma, epsilon=1.0)
            a0, a1, a2 = scripted.actions

            # Reconstruct weights step-by-step using the EXACT SARSA formula.
            w = np.zeros(NUM_FEATURES, dtype=np.float64)
            phi0 = feature_vector(s0, a0)
            phi1 = feature_vector(s1, a1)
            phi2 = feature_vector(s2, a2)

            # Step 0: w0 = 0 -> q0 = 0, q1 = 0 -> w1 = alpha * r0 * phi0
            w1 = w + alpha * (2.5 + gamma * float(np.dot(w, phi1)) - float(np.dot(w, phi0))) * phi0

            # Check whether a2 is strictly non-greedy under w1 at s2!
            _, q_s2_all, _, _ = JointSarsaAgent(weights=w1).score_legal_actions(s2)
            max_q_s2 = float(np.max(q_s2_all))
            actual_q_s2 = float(np.dot(w1, phi2))
            if max_q_s2 - actual_q_s2 > 1e-4:
                chosen_seed = cand_seed
                # Step 1 (SARSA uses actual_q_s2, Q-learning would use max_q_s2):
                q1_under_w1 = float(np.dot(w1, phi1))
                w2_sarsa = w1 + alpha * (1.0 + gamma * actual_q_s2 - q1_under_w1) * phi1
                w2_qlearn = w1 + alpha * (1.0 + gamma * max_q_s2 - q1_under_w1) * phi1

                # Step 2 (terminal: future value = 0):
                q2_under_w2_sarsa = float(np.dot(w2_sarsa, phi2))
                w3_sarsa = w2_sarsa + alpha * (0.5 - q2_under_w2_sarsa) * phi2

                q2_under_w2_qlearn = float(np.dot(w2_qlearn, phi2))
                w3_qlearn = w2_qlearn + alpha * (0.5 - q2_under_w2_qlearn) * phi2

                np.testing.assert_allclose(ag.weights, w3_sarsa, rtol=0.0, atol=1e-12)
                self.assertGreater(float(np.linalg.norm(ag.weights - w3_qlearn)), 1e-5)
                break

        self.assertIsNotNone(chosen_seed, "Expected to find a seed selecting a non-greedy exploratory next action")

    def test_zero_future_value_on_terminated_and_truncated(self) -> None:
        """Both terminated=True and truncated=True must set bootstrap future Q-value to 0."""
        with _make_fast_env("y", "shaped") as env:
            s0, _ = env.reset(seed=31)
            s1, _, _, _, _ = env.step(int(legal_actions(s0)[0]))

        for label, term, trunc in (("terminated", True, False), ("truncated", False, True)):
            with self.subTest(stop_reason=label):
                # Train 2 episodes of 1 step each (total steps=2) so episode 2 starts with non-zero w!
                scripted = _ScriptedEnv(
                    [s0, s1],
                    transitions=[(3.0, term, trunc)],
                )
                ag = train_agent(scripted, seed=19, steps=2, alpha=0.05, gamma=0.95, epsilon=0.0)
                self.assertEqual(scripted.step_calls, 2)
                # Episode 1 resets at start; episode 2 resets after done; no extra reset after final step.
                self.assertEqual(scripted.reset_calls, 2)

                a_ep1, a_ep2 = scripted.actions
                phi_ep1 = feature_vector(s0, a_ep1)
                phi_ep2 = feature_vector(s0, a_ep2)

                # Episode 1 update (done -> future value 0):
                w = np.zeros(NUM_FEATURES, dtype=np.float64)
                w = w + 0.05 * (3.0 - float(np.dot(w, phi_ep1))) * phi_ep1

                # Confirm s1 WOULD have a non-zero Q value under w if erroneously bootstrapped.
                _, q_s1_all, _, _ = JointSarsaAgent(weights=w).score_legal_actions(s1)
                self.assertGreater(float(np.max(np.abs(q_s1_all))), 1e-3)

                # Episode 2 update (done -> future value MUST still be 0):
                w_expected = w + 0.05 * (3.0 - float(np.dot(w, phi_ep2))) * phi_ep2
                np.testing.assert_allclose(ag.weights, w_expected, rtol=0.0, atol=1e-12)

    def test_exact_step_counting_across_episodes(self) -> None:
        """train_agent must execute and count exact `steps` environment actions across resets."""
        for target_steps in (1, 17, 64):
            with self.subTest(steps=target_steps):
                with _make_fast_env("y", "shaped") as raw_env:
                    wrapped = _StepCountingWrapper(raw_env)
                    agent = train_agent(wrapped, seed=101, steps=target_steps)
                    self.assertEqual(wrapped.step_calls, target_steps)
                    diag = agent.diagnostics()
                    self.assertEqual(diag["training"]["steps"], target_steps)
                    self.assertEqual(diag["training"]["updates"], target_steps)

    def test_nonfinite_guard_features_q_weights_rewards(self) -> None:
        """Explicit nonfinite guards must reject NaN/Inf in features, weights, Q-values, and rewards."""
        with _make_fast_env("y", "shaped") as env:
            obs, _ = env.reset(seed=7)

        # 1. NaN in site_rates -> raises FloatingPointError.
        bad_obs = _clone_obs(obs)
        bad_obs["site_rates"][0, 0, 0] = np.nan
        with self.assertRaises(FloatingPointError):
            JointSarsaAgent()(bad_obs)

        # 2. NaN/Inf in weights -> rejected on construction, inference, and save.
        bad_w = np.zeros(NUM_FEATURES, dtype=np.float64)
        bad_w[0] = np.inf
        with self.assertRaises(FloatingPointError):
            JointSarsaAgent(weights=bad_w)

        agent = JointSarsaAgent()
        agent.weights[0] = np.nan
        with self.assertRaises(FloatingPointError):
            agent(obs)
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FloatingPointError):
                agent.save(Path(tmpdir) / "bad.json")

        # 3. NaN reward during training -> raises FloatingPointError.
        scripted_nan = _ScriptedEnv([obs, obs], transitions=[(float("nan"), True, False)])
        with self.assertRaises(FloatingPointError):
            train_agent(scripted_nan, seed=5, steps=1)

        # 4. Huge finite reward -> td_clip activates safely, keeping weights finite.
        scripted_huge = _ScriptedEnv([obs, obs], transitions=[(1e6, True, False)])
        clipped_agent = train_agent(scripted_huge, seed=5, steps=1, td_clip=50.0)
        self.assertTrue(np.isfinite(clipped_agent.weights).all())
        self.assertEqual(clipped_agent.diagnostics()["training"]["clipped_updates"], 1)

    def test_deterministic_eval_and_save_load_reproducibility(self) -> None:
        """Saved checkpoints must reload portably and reproduce identical deterministic actions."""
        # Zero weights tie-break strictly by smallest legal action index.
        with _make_fast_env("y", "shaped") as env:
            obs0, _ = env.reset(seed=55)
        zero_agent = JointSarsaAgent()
        self.assertEqual(zero_agent(obs0), int(legal_actions(obs0)[0]))

        # Train via unified contract dispatcher on fast env.
        with _make_fast_env("y", "shaped") as env:
            agent = train_model("joint_sarsa", env, seed=101, steps=96)

        sample_obs = []
        for tgt in ("y", "y-risk"):
            with _make_fast_env(tgt, "shaped") as env:
                for ep_seed in (1, 2, 3, 4):
                    o, _ = env.reset(seed=ep_seed)
                    sample_obs.append(o)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "checkpoint.json"
            saved_path = agent.save(ckpt)
            self.assertEqual(saved_path, ckpt)

            raw_json = json.loads(ckpt.read_text(encoding="utf-8"))
            self.assertEqual(raw_json["format"], CHECKPOINT_FORMAT)
            self.assertEqual(raw_json["feature_names"], list(FEATURE_NAMES))
            self.assertEqual(len(raw_json["weights"]), NUM_FEATURES)
            self.assertEqual(raw_json["hyperparameters"]["alpha"], DEFAULT_ALPHA)
            self.assertEqual(raw_json["hyperparameters"]["gamma"], DEFAULT_GAMMA)
            self.assertEqual(raw_json["hyperparameters"]["epsilon"], DEFAULT_EPSILON)

            # Contract reload verifier checks determinism, legality, and exact agreement.
            reload_report = verify_agent_reload("joint_sarsa", agent, ckpt, sample_obs)
            self.assertTrue(reload_report["reload_verified"])
            self.assertEqual(reload_report["checked_observations"], len(sample_obs))

            reloaded = load_agent("joint_sarsa", ckpt)
            np.testing.assert_allclose(reloaded.weights, agent.weights, rtol=0.0, atol=0.0)

            diag = get_agent_diagnostics(agent)
            self.assertGreater(diag["calls"], 0)
            self.assertGreater(diag["weight_norm"], 0.0)
            self.assertGreater(diag["max_abs_weight"], 0.0)
            self.assertEqual(diag["feature_names"], list(FEATURE_NAMES))

            # Corrupted format or mismatched feature list must raise ValueError.
            bad_fmt = Path(tmpdir) / "bad_format.json"
            bad_fmt.write_text(json.dumps({**raw_json, "format": "wrong-v0"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                JointSarsaAgent.load(bad_fmt)

            bad_feats = Path(tmpdir) / "bad_feats.json"
            bad_feats.write_text(
                json.dumps({**raw_json, "feature_names": list(FEATURE_NAMES[:-1])}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                JointSarsaAgent.load(bad_feats)

    def test_explain_decision_move_and_dose(self) -> None:
        """explain_decision must break down top feature contributions for both move and dose."""
        with _make_fast_env("y", "shaped") as env:
            agent = train_agent(env, seed=101, steps=128)
            obs, _ = env.reset(seed=72)

        chosen = agent(obs)
        exp = agent.explain_decision(obs, top_k=5)

        # Strictly JSON-serializable without NaN/Inf.
        serialized = json.dumps(exp, allow_nan=False)
        self.assertIsInstance(serialized, str)

        self.assertEqual(exp["chosen_action"], chosen)
        slot, neighbor, dose = decode_action(chosen)
        self.assertEqual(exp["chosen_command"]["slot"], slot)
        self.assertEqual(exp["chosen_command"]["neighbor"], neighbor)
        self.assertEqual(exp["chosen_command"]["dose"], dose)

        # Sum of per-feature contributions must equal chosen Q-value.
        total_contrib = sum(item["contribution"] for item in exp["contributions"].values())
        self.assertAlmostEqual(total_contrib, exp["chosen_q"], places=10)

        # Move explanation compares against best alternative (slot, neighbor).
        move_exp = exp["move_explanation"]
        self.assertIsNotNone(move_exp["runner_up_move"])
        self.assertGreaterEqual(move_exp["q_margin"], 0.0)
        self.assertGreater(len(move_exp["top_differences"]), 0)
        self.assertIn("Move", move_exp["summary"])

        # Dose explanation compares against competing doses for the same (slot, neighbor).
        dose_exp = exp["dose_explanation"]
        self.assertEqual(dose_exp["chosen_dose"], dose)
        self.assertEqual(len(dose_exp["same_move_doses"]), 3)
        self.assertIsNotNone(dose_exp["runner_up_dose"])
        self.assertGreaterEqual(dose_exp["q_margin"], 0.0)
        self.assertGreater(len(dose_exp["top_differences"]), 0)
        self.assertIn("Dose", dose_exp["summary"])

        # Overall runner-up also populated.
        self.assertIsNotNone(exp["runner_up_overall"])
        self.assertGreaterEqual(exp["runner_up_overall"]["q_margin"], 0.0)

        # Also test explain_decision when only dose 1 is affordable (budget[1] == 1).
        low_obs = _clone_obs(obs)
        low_obs["budget"][1] = 1
        for a in range(36):
            if decode_action(a)[2] > 1:
                low_obs["action_mask"][a] = 0
        low_exp = agent.explain_decision(low_obs)
        self.assertEqual(low_exp["dose_explanation"]["chosen_dose"], 1)
        self.assertIsNone(low_exp["dose_explanation"]["runner_up_dose"])
        self.assertIn("only affordable", low_exp["dose_explanation"]["summary"])

    def test_tiny_hybrid_backend_sanity(self) -> None:
        """Lightweight <=16-step hybrid backend check verifying end-to-end contract compatibility."""
        with make_env("y", reward_fn=get_reward_fn("shaped")) as env:
            agent = train_agent(env, seed=71, steps=8)
            obs_a, _ = env.reset(seed=72)
            obs_b, _, _, _, _ = env.step(agent(obs_a))

        self.assertEqual(agent.diagnostics()["training"]["steps"], 8)
        self.assertTrue(np.isfinite(agent.weights).all())

        samples = [obs_a]
        if len(legal_actions(obs_b)) > 0:
            samples.append(obs_b)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "hybrid_ckpt.json"
            agent.save(ckpt)
            report = verify_agent_reload("joint_sarsa", agent, ckpt, samples)
            self.assertTrue(report["reload_verified"])

        exp = agent.explain_decision(obs_a)
        self.assertIn(exp["chosen_action"], legal_actions(obs_a))
        self.assertTrue(np.isfinite(exp["chosen_q"]))


if __name__ == "__main__":
    unittest.main()
