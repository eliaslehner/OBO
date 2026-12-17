"""Independent contract and integrity tests for y_lab (owned by @verifier).

Run with:
    JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=atomfab/hackathon \
    atomfab/.venv/bin/python -m unittest discover -s atomfab/hackathon/y_lab -p "test_contract.py" -v
"""
from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

Y_LAB_DIR = Path(__file__).resolve().parent
HACKATHON_DIR = Y_LAB_DIR.parent
REPO_ROOT = HACKATHON_DIR.parent.parent
if str(HACKATHON_DIR) not in sys.path:
    sys.path.insert(0, str(HACKATHON_DIR))

from atomfab_gym import (
    FabricationEnv,
    decode_action,
    encode_action,
    legal_actions,
    silicon_sites,
)
from atomfab_gym.agents.reference import baseline

from y_lab import contract


EXPECTED_CONFIG_EXACT = {
    "backend": "hybrid",
    "targets": {
        "y": {
            "name": "Y",
            "nx": 3,
            "ny": 2,
            "target": [3, 11, 12, 13],
            "protected": [6],
            "sensitive": [4],
        },
        "y-risk": {
            "name": "Y with sensitive arm",
            "nx": 3,
            "ny": 2,
            "target": [3, 11, 12, 13],
            "protected": [6],
            "sensitive": [4, 11],
        },
    },
    "settings": {
        "displacement": 3,
        "actions": 18,
        "exposure": 32,
        "scenario": "fabrication",
    },
    "train": {
        "steps": 1536,
        "seeds": [101, 211, 307],
        "shuffle_seed": 9182,
    },
    "models": {
        "dose_q": ["shaped", "sparse", "damage8"],
        "route_q": ["shaped", "sparse", "damage8"],
        "joint_sarsa": ["shaped", "sparse", "damage8"],
        "exposure": ["shaped"],
    },
    "baselines": ["random", "greedy", "dose_aware"],
    "comparators": ["fixed_two", "planner_two"],
    "dev": {"episodes": 64, "seed": 3615101},
    "final": {"episodes": 200, "seed": None},
}


class ContractSpyEnv(gym.Wrapper):
    """Lightweight spy wrapper enforcing the SWARM_PLAN.md training contract."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.reset_calls: int = 0
        self.reset_seeds: list[int | None] = []
        self.step_calls: int = 0
        self.illegal_actions: list[tuple[int, Any]] = []
        self.stepped_after_done: int = 0
        self.needs_reset: bool = True
        self.last_obs: dict[str, Any] | None = None
        self.observed_states: list[dict[str, Any]] = []

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.reset_calls += 1
        self.reset_seeds.append(seed)
        self.needs_reset = False
        self.last_obs = obs
        if len(self.observed_states) < 12:
            self.observed_states.append(copy.deepcopy(obs))
        return obs, info

    def step(self, action):
        if self.needs_reset:
            self.stepped_after_done += 1
        if self.last_obs is not None:
            legal = legal_actions(self.last_obs)
            if (
                isinstance(action, (bool, np.bool_))
                or not isinstance(action, (int, np.integer))
                or int(action) not in legal
            ):
                self.illegal_actions.append((self.step_calls, action))
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.step_calls += 1
        self.last_obs = obs
        if terminated or truncated:
            self.needs_reset = True
        elif len(self.observed_states) < 12:
            self.observed_states.append(copy.deepcopy(obs))
        return obs, reward, terminated, truncated, info


def _assert_all_finite_json(obj: Any, path: str = "root") -> None:
    """Recursively verify a decoded JSON object contains no NaN/Inf floats."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite_json(v, f"{path}[{i}]")


def _make_one_exposure_obs(obs: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `obs` with remaining exposure = 1 and dose > 1 masked out."""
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
    """Return a copy of `obs` where persistent Si atom IDs are reversed vs site order."""
    perm = copy.deepcopy(obs)
    si_mask = perm["si_at_site"].astype(bool)
    sites = np.flatnonzero(si_mask)
    if len(sites) < 2:
        return perm
    atom_ids = perm["atom_at_site"].copy()
    # Reverse the atom IDs on the occupied Si sites so persistent slot order != site order
    old_order = list(silicon_sites(obs))
    reversed_ids = atom_ids[sites][::-1].copy()
    atom_ids[sites] = reversed_ids
    perm["atom_at_site"] = atom_ids
    new_order = list(silicon_sites(perm))
    assert new_order != old_order, "Failed to permute persistent silicon_sites order"

    # Remap action_mask from old slot index to new slot index
    old_slot_of_site = {site: idx for idx, site in enumerate(old_order)}
    new_slot_of_site = {site: idx for idx, site in enumerate(new_order)}
    new_mask = np.zeros_like(perm["action_mask"])
    for a in np.flatnonzero(obs["action_mask"]):
        old_slot, direction, dose = decode_action(int(a))
        origin = old_order[old_slot]
        new_slot = new_slot_of_site[origin]
        new_mask[encode_action(new_slot, direction, dose)] = 1
    perm["action_mask"] = new_mask
    return perm


def audit_model_contract(
    test_case: unittest.TestCase,
    model_name: str,
    *,
    steps: int = 24,
    seed: int = 71,
    backend: str = "fast",
) -> None:
    """Audit a model module against every requirement in SWARM_PLAN.md / contract.py."""
    design = contract.build_design("y")
    settings = contract.build_settings()

    with FabricationEnv(design, settings, manual=False, backend=backend) as raw_env:
        spy = ContractSpyEnv(raw_env)
        agent = contract.train_model(model_name, spy, seed, steps=steps)

        # 1. Exact step count and reset discipline
        test_case.assertEqual(
            spy.step_calls,
            steps,
            f"{model_name} took {spy.step_calls} steps, expected exact {steps}",
        )
        test_case.assertGreaterEqual(spy.reset_calls, 1)
        test_case.assertEqual(
            spy.reset_seeds[0],
            seed,
            f"{model_name} must call env.reset(seed={seed}) first, got {spy.reset_seeds[0]!r}",
        )
        test_case.assertEqual(
            spy.stepped_after_done,
            0,
            f"{model_name} stepped after terminated or truncated without resetting",
        )
        test_case.assertEqual(
            spy.illegal_actions,
            [],
            f"{model_name} emitted illegal training actions: {spy.illegal_actions[:5]}",
        )

        sample_obs = spy.observed_states[:6]
        test_case.assertTrue(len(sample_obs) >= 2)
        low_obs = _make_one_exposure_obs(sample_obs[0])
        perm_obs = _make_permuted_slot_obs(sample_obs[0])
        all_test_obs = list(sample_obs) + [low_obs, perm_obs]

        # 2. Inference takes ZERO extra simulator steps, is deterministic, and legal
        steps_before_infer = spy.step_calls
        for idx, obs in enumerate(all_test_obs):
            if hasattr(agent, "reset") and callable(agent.reset):
                agent.reset()
            a1 = contract.assert_legal_action(obs, agent(obs))
            a2 = contract.assert_legal_action(obs, agent(obs))
            test_case.assertEqual(a1, a2, f"{model_name} non-deterministic at obs[{idx}]")
            if idx == len(sample_obs):  # 1-exposure edge case
                _, _, dose = decode_action(a1)
                test_case.assertEqual(
                    dose, 1, f"{model_name} chose dose {dose} when remaining exposure == 1"
                )
        test_case.assertEqual(
            spy.step_calls,
            steps_before_infer,
            f"{model_name} called env.step() during inference!",
        )

        # 3. Diagnostics (if present) are JSON-serializable and finite
        diag = contract.get_agent_diagnostics(agent)
        _assert_all_finite_json(diag, f"{model_name}.diagnostics")

        # 4. Save/load exact reproduction and finite checkpoint JSON
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "checkpoint.json"
            agent.save(ckpt)
            test_case.assertTrue(ckpt.is_file(), f"{model_name}.save did not create file")
            payload = json.loads(ckpt.read_text(encoding="utf-8"))
            _assert_all_finite_json(payload, f"{model_name}.checkpoint")
            reload_info = contract.verify_agent_reload(model_name, agent, ckpt, all_test_obs)
            test_case.assertTrue(reload_info["reload_verified"])

    # 5. Reproducibility: second fit with same seed yields identical actions
    with FabricationEnv(design, settings, manual=False, backend=backend) as raw_env2:
        spy2 = ContractSpyEnv(raw_env2)
        agent2 = contract.train_model(model_name, spy2, seed, steps=steps)
        test_case.assertEqual(spy2.step_calls, steps)
        for idx, obs in enumerate(all_test_obs):
            test_case.assertEqual(
                int(agent(obs)),
                int(agent2(obs)),
                f"{model_name} not reproducible across identical seed fits at obs[{idx}]",
            )


class TestConfigAndPlanContract(unittest.TestCase):
    def test_config_matches_swarm_plan_exactly(self):
        cfg = contract.load_config()
        # Allow final.seed to be unlocked only after a frozen selection exists
        expected = copy.deepcopy(EXPECTED_CONFIG_EXACT)
        selection_file = contract.SWARM_RUNS_DIR / "selection.json"
        if selection_file.is_file() and cfg["final"]["seed"] is not None:
            self.assertIsInstance(cfg["final"]["seed"], int)
            self.assertGreaterEqual(cfg["final"]["seed"], 0)
            expected["final"]["seed"] = cfg["final"]["seed"]
        self.assertEqual(cfg, expected)

    def test_validate_config_rejects_bad_backend_or_missing_keys(self):
        cfg = contract.load_config()
        bad_backend = copy.deepcopy(cfg)
        bad_backend["backend"] = "fast"
        with self.assertRaises(ValueError):
            contract.validate_config(bad_backend)

        missing_target = copy.deepcopy(cfg)
        del missing_target["targets"]["y-risk"]
        with self.assertRaises(ValueError):
            contract.validate_config(missing_target)

        dup_seeds = copy.deepcopy(cfg)
        dup_seeds["train"]["seeds"] = [101, 101, 307]
        with self.assertRaises(ValueError):
            contract.validate_config(dup_seeds)

        bad_model = copy.deepcopy(cfg)
        bad_model["models"]["unknown_model"] = ["shaped"]
        with self.assertRaises(ValueError):
            contract.validate_config(bad_model)

    def test_dev_evaluation_plan_hashes_and_backend(self):
        cfg = contract.load_config()
        for target_key, expected_prefix in contract.EXPECTED_DEV_PLAN_PREFIXES.items():
            plan = contract.make_evaluation_plan(
                target_key, episodes=cfg["dev"]["episodes"], cfg=cfg
            )
            self.assertEqual(plan.backend, "hybrid")
            self.assertFalse(plan.manual)
            self.assertEqual(plan.episodes, 64)
            self.assertTrue(
                plan.digest.startswith(expected_prefix),
                f"Target {target_key}: digest {plan.digest[:12]} != expected {expected_prefix}",
            )

    def test_constants_and_worker_env_vars(self):
        self.assertEqual(contract.MAX_CONCURRENT_WORKERS, 2)
        expected_env = {
            "JAX_PLATFORMS": "cpu",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
        for k, v in expected_env.items():
            self.assertEqual(contract.WORKER_ENV_VARS.get(k), v)


class TestJobPlanContract(unittest.TestCase):
    def test_job_counts_order_and_determinism(self):
        core = contract.build_job_plan(group="core")
        remaining = contract.build_job_plan(group="remaining")
        all_jobs = contract.build_job_plan(group="all")
        all_jobs_repeat = contract.build_job_plan(group="all")

        self.assertEqual(len(core), 24)
        self.assertEqual(len(remaining), 36)
        self.assertEqual(len(all_jobs), 60)
        self.assertEqual([j.job_id for j in all_jobs], [j.job_id for j in all_jobs_repeat])

        # Core 24 come strictly first
        self.assertEqual([j.job_id for j in all_jobs[:24]], [j.job_id for j in core])
        self.assertEqual([j.job_id for j in all_jobs[24:]], [j.job_id for j in remaining])

        # Unique job IDs, exact steps and seeds
        ids = [j.job_id for j in all_jobs]
        self.assertEqual(len(set(ids)), 60)
        self.assertTrue(all(j.steps == 1536 for j in all_jobs))
        self.assertEqual({j.seed for j in all_jobs}, {101, 211, 307})
        self.assertEqual({j.target for j in all_jobs}, {"y", "y-risk"})
        self.assertTrue(all(j.model in ("dose_q", "exposure") for j in core))
        self.assertTrue(all(j.model in ("route_q", "joint_sarsa") for j in remaining))


class TestControlsAndLegality(unittest.TestCase):
    def test_assert_legal_action(self):
        design = contract.build_design("y")
        settings = contract.build_settings()
        with FabricationEnv(design, settings, manual=False, backend="fast") as env:
            obs, _ = env.reset(seed=101)
            legal = legal_actions(obs)
            self.assertEqual(contract.assert_legal_action(obs, int(legal[0])), int(legal[0]))
            self.assertEqual(contract.assert_legal_action(obs, legal[0]), int(legal[0]))

            # Reject bool, float, None, and illegal index
            for bad in (True, False, 1.5, None, -1, 999):
                with self.assertRaises(ValueError):
                    contract.assert_legal_action(obs, bad)
            illegal = [i for i in range(len(obs["action_mask"])) if obs["action_mask"][i] == 0]
            if illegal:
                with self.assertRaises(ValueError):
                    contract.assert_legal_action(obs, illegal[0])

    def test_fixed_two_and_planner_two_match_spec_and_budget1(self):
        greedy = baseline("greedy")
        planner = baseline("planner")
        for target_key in ("y", "y-risk"):
            design = contract.build_design(target_key)
            settings = contract.build_settings()
            with FabricationEnv(design, settings, manual=False, backend="fast") as env:
                for seed in (101, 211):
                    obs, _ = env.reset(seed=seed)
                    # Normal budget (exposure=32 -> dose=2)
                    ft = contract.fixed_two(obs)
                    pt = contract.planner_two(obs)
                    g_slot, g_dir, _ = decode_action(greedy(obs))
                    p_slot, p_dir, _ = decode_action(planner(obs))
                    self.assertEqual(decode_action(ft), (g_slot, g_dir, 2))
                    self.assertEqual(decode_action(pt), (p_slot, p_dir, 2))
                    self.assertIn(ft, legal_actions(obs))
                    self.assertIn(pt, legal_actions(obs))

                    # Budget = 1 edge case -> dose must clamp to 1
                    low = _make_one_exposure_obs(obs)
                    ft_low = contract.fixed_two(low)
                    pt_low = contract.planner_two(low)
                    self.assertEqual(decode_action(ft_low)[2], 1)
                    self.assertEqual(decode_action(pt_low)[2], 1)
                    self.assertIn(ft_low, legal_actions(low))
                    self.assertIn(pt_low, legal_actions(low))


class TestModelContract(unittest.TestCase):
    def test_exposure_reference_contract(self):
        audit_model_contract(self, "exposure", steps=24, seed=71, backend="fast")

    def test_custom_models_if_implemented(self):
        for model_name in contract.CUSTOM_MODELS:
            spec = contract.MODEL_REGISTRY[model_name]
            module_file = Y_LAB_DIR / f"{model_name}.py"
            if not module_file.is_file():
                continue
            with self.subTest(model=model_name):
                audit_model_contract(self, model_name, steps=24, seed=71, backend="fast")


class TestRepoIntegrity(unittest.TestCase):
    def test_starter_and_atomfab_gym_untouched(self):
        diff = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "atomfab/hackathon/starter.ipynb", "atomfab/atomfab_gym"],
            cwd=str(REPO_ROOT),
            text=True,
        ).strip()
        self.assertEqual(
            diff,
            "",
            f"Forbidden modifications detected in starter.ipynb or atomfab_gym/:\n{diff}",
        )


class TestSchedulerAndResourcesContract(unittest.TestCase):
    def test_exclusive_lock_blocks_second_scheduler(self):
        from y_lab.run import SchedulerLock, SchedulerLockError

        with tempfile.TemporaryDirectory() as tmpdir:
            lock_path = Path(tmpdir) / "scheduler.lock"
            with SchedulerLock(lock_path, purpose="test-holder"):
                # Another process attempting to acquire the same lock must fail immediately
                probe_code = (
                    "import sys\n"
                    f"sys.path.insert(0, {str(HACKATHON_DIR)!r})\n"
                    "from y_lab.run import SchedulerLock, SchedulerLockError\n"
                    "try:\n"
                    f"    SchedulerLock({str(lock_path)!r}, purpose='test-contender').acquire()\n"
                    "except SchedulerLockError:\n"
                    "    sys.exit(42)\n"
                    "sys.exit(1)\n"
                )
                proc = subprocess.run(
                    [sys.executable, "-c", probe_code],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(
                    proc.returncode,
                    42,
                    f"Second scheduler was not blocked by flock! rc={proc.returncode}, stderr={proc.stderr}",
                )

    def test_max_workers_hard_capped_at_two(self):
        from y_lab.resources import AdaptiveConcurrencyController
        from y_lab.run import BoundedWorkerPool, run_evaluation_command, run_training_jobs

        for bad in (0, -1, 3, 4, 8, True):
            with self.assertRaises(ValueError):
                AdaptiveConcurrencyController(max_workers=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                BoundedWorkerPool(max_workers=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run_training_jobs([], max_workers=bad, acquire_lock=False)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run_evaluation_command(split="dev", max_workers=bad)  # type: ignore[arg-type]

    def test_adaptive_controller_throttle_pause_and_unreliable_fallback(self):
        from y_lab.resources import AdaptiveConcurrencyController, ResourceSnapshot

        def make_snap(**overrides) -> ResourceSnapshot:
            base = dict(
                timestamp=1000.0,
                monitoring_reliable=True,
                probe_errors=(),
                cpu_count=8,
                cpu_percent=20.0,
                load_1m=1.0,
                load_per_core=0.125,
                mem_total_mib=16384.0,
                mem_available_mib=8192.0,
                mem_used_pct=50.0,
                memory_pressure_level=1,
                memory_free_pct=60.0,
                swap_total_mib=2048.0,
                swap_used_mib=100.0,
                swap_out_mib_total=10.0,
                worker_rss_mib=500.0,
                worker_rss_by_pid={123: 500.0},
            )
            base.update(overrides)
            return ResourceSnapshot(**base)

        ctrl = AdaptiveConcurrencyController(max_workers=2, sustained_cpu_samples=2, stability_samples=2)
        # Healthy -> 2 workers
        d0 = ctrl.evaluate_snapshot(make_snap())
        self.assertEqual(d0.target_workers, 2)
        self.assertEqual(d0.action, "run_two")

        # Unreliable monitoring -> strictly fallback to 1 worker
        d_unrel = ctrl.evaluate_snapshot(make_snap(monitoring_reliable=False, probe_errors=("probe_failed",)))
        self.assertEqual(d_unrel.target_workers, 1)
        self.assertEqual(d_unrel.action, "fallback_one")

        # Critical memory pressure -> pause (0 workers)
        d_pause = ctrl.evaluate_snapshot(make_snap(memory_pressure_level=4))
        self.assertEqual(d_pause.target_workers, 0)
        self.assertEqual(d_pause.action, "pause")

        # High worker RSS (> 3276 MiB) -> throttle to 1 and reclaim idle worker
        d_rss = ctrl.evaluate_snapshot(make_snap(worker_rss_mib=3500.0))
        self.assertEqual(d_rss.target_workers, 1)
        self.assertEqual(d_rss.action, "throttle_one")
        self.assertTrue(d_rss.reclaim_idle_worker)

        # Recovery requires stability_samples consecutive healthy snapshots
        d_rec1 = ctrl.evaluate_snapshot(make_snap())
        self.assertEqual(d_rec1.target_workers, 1)
        d_rec2 = ctrl.evaluate_snapshot(make_snap())
        self.assertEqual(d_rec2.target_workers, 2)
        self.assertEqual(d_rec2.action, "run_two")

        # Swap surge -> throttle to 1
        d_swap = ctrl.evaluate_snapshot(make_snap(swap_out_mib_total=120.0))
        self.assertEqual(d_swap.target_workers, 1)
        self.assertEqual(d_swap.action, "throttle_one")

    def test_spawn_pool_env_vars_and_context(self):
        import os

        # Run in a clean subprocess with WORKER_ENV_VARS unset in parent so we verify
        # workers receive all 6 scoped env vars BEFORE importing numpy/jax.
        clean_env = {k: v for k, v in os.environ.items() if k not in contract.WORKER_ENV_VARS}
        clean_env["PYTHONPATH"] = str(HACKATHON_DIR)
        probe = (
            "import json, os\n"
            "from y_lab.run import BoundedWorkerPool, _worker_identity\n"
            "from y_lab.contract import WORKER_ENV_VARS\n"
            "with BoundedWorkerPool(max_workers=1) as pool:\n"
            "    ctx_method = pool._ctx.get_start_method()\n"
            "    ident = pool.submit(_worker_identity, 0.0).result(timeout=20)\n"
            "parent_env = {k: os.environ.get(k) for k in WORKER_ENV_VARS}\n"
            "print(json.dumps({'ctx': ctx_method, 'ident': ident, 'parent_env': parent_env}))\n"
        )
        out = subprocess.check_output(
            [sys.executable, "-c", probe],
            env=clean_env,
            text=True,
            timeout=30,
        ).strip()
        data = json.loads(out)
        self.assertEqual(data["ctx"], "spawn")
        self.assertEqual(data["ident"]["env"], contract.WORKER_ENV_VARS)
        self.assertEqual(data["ident"]["nice_requested"], 10)
        # Parent env must NOT be permanently polluted with worker-scoped env vars
        for k in contract.WORKER_ENV_VARS:
            self.assertIsNone(data["parent_env"][k])


if __name__ == "__main__":
    unittest.main()
