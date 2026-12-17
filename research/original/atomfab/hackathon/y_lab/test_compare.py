"""Unit tests for y_lab.evaluate and y_lab.compare (controls, pairing, selection, bootstrap CI, exports)."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

# Ensure atomfab/hackathon is importable regardless of cwd
HACKATHON_DIR = Path(__file__).resolve().parent.parent
if str(HACKATHON_DIR) not in sys.path:
    sys.path.insert(0, str(HACKATHON_DIR))

from atomfab_gym import FabricationEnv, decode_action, encode_action, legal_actions
from atomfab_gym.agents.reference import baseline

from y_lab.compare import (
    PairingError,
    SelectionError,
    analyze_episodes,
    build_comparison_tables,
    export_all_comparison_artifacts,
    format_comparison_markdown,
    paired_bootstrap_completion_ci,
    paired_comparison_episodes,
    select_winning_policy,
    summarize_episode_list,
    verify_bundle_pairing,
)
from y_lab.contract import (
    build_design,
    build_settings,
    fixed_two as contract_fixed_two,
    load_config,
    make_evaluation_plan,
    planner_two as contract_planner_two,
)
from y_lab.evaluate import (
    BASELINES,
    DEFAULT_FORBIDDEN_FINAL_SEEDS,
    FinalTestLockedError,
    control_comparators,
    evaluate_target_seed_bundle,
    fixed_two,
    generate_fresh_final_seed,
    planner_two,
    validate_final_seed,
    verify_dev_plan_hash,
)


# ---------------------------------------------------------------------------
# Synthetic report builders for fast, deterministic unit tests
# ---------------------------------------------------------------------------

def _make_episode(
    episode_seed: int,
    initial: list[int],
    *,
    complete: bool = True,
    valid: bool = True,
    damage_events: int = 0,
    actions: int = 4,
    exposure: int = 8,
    accuracy_pct: float = 100.0,
    termination: str | None = None,
    invalid_reason: str | None = None,
    invalid_actions: int = 0,
    protected_violations: int = 0,
    frames: list[dict] | None = None,
) -> dict:
    if termination is None:
        if not valid:
            termination = "invalid" if invalid_actions > 0 else "unstable"
        elif complete:
            termination = "complete"
        elif damage_events > 0:
            termination = "synthetic_damage"
        else:
            termination = "action_limit"
    if frames is None:
        frames = [
            {
                "sites": list(initial),
                "action": None,
                "event": "initial",
                "exposure": 0,
                "sites_by_slot": list(initial),
                "remaining_actions": 18,
                "remaining_exposure": 32,
            }
        ]
    return {
        "episode_seed": int(episode_seed),
        "initial": list(initial),
        "final": [3, 11, 12, 13] if complete else list(initial),
        "frames": frames,
        "metrics": {
            "valid": bool(valid),
            "invalid_reason": invalid_reason if not valid else None,
            "termination": termination,
            "silicon_count": 4,
            "initial_distance": 3,
            "final_distance": 0 if complete else 2,
            "accuracy_pct": float(accuracy_pct),
            "exact_completion": bool(valid and complete),
            "progress": 1.0 if complete else 0.33,
            "damage_events": int(damage_events),
            "damage_free_completion": bool(valid and complete and damage_events == 0),
            "exposure": int(exposure),
            "exposure_budget_pct": 100.0 * exposure / 32.0,
            "distance_per_exposure": (3.0 / exposure) if (valid and complete and exposure > 0) else None,
            "actions": int(actions),
            "distance_per_action": (3.0 / actions) if (valid and complete and actions > 0) else None,
            "intended_exchanges": 3 if complete else 1,
            "unintended_exchanges": 0,
            "unsuccessful_irradiations": damage_events,
            "protected_violations": int(protected_violations),
            "invalid_actions": int(invalid_actions),
        },
    }


def _make_report(
    runs: dict[str, list[dict]],
    *,
    declaration_sha256: str = "4c4d931717a10000000000000000000000000000000000000000000000000000",
    evaluation_seed: int = 3615101,
    primary_policy_name: str | None = None,
) -> dict:
    rep: dict = {
        "format": "atomfab-evaluation-v1",
        "declaration_sha256": declaration_sha256,
        "evaluation_seed": evaluation_seed,
        "runs": runs,
    }
    if primary_policy_name is not None:
        rep["primary_policy_name"] = primary_policy_name
        rep["policy_aliases"] = {"policy": primary_policy_name}
    return rep


def _base_starts(n: int = 6) -> list[tuple[int, list[int]]]:
    starts = [
        (1001, [0, 10, 12, 13]),
        (1002, [2, 10, 12, 14]),
        (1003, [1, 8, 12, 13]),
        (1004, [0, 10, 12, 13]),  # intentional repeat to test distinct_starts
        (1005, [3, 9, 14, 15]),
        (1006, [5, 11, 12, 14]),
    ]
    return starts[:n]


def _build_synthetic_bundle(
    method_specs_by_target: dict[str, dict[str, dict[int, list[dict]]]],
    *,
    eval_seed: int = 3615101,
) -> dict[str, dict[int, dict]]:
    """Convert target -> method -> seed -> episodes into target -> seed -> report."""
    shas = {
        "y": "4c4d931717a1" + "0" * 52,
        "y-risk": "4113b2926037" + "0" * 52,
    }
    reports_by_target: dict[str, dict[int, dict]] = {}
    for target, method_map in method_specs_by_target.items():
        seeds = sorted({s for m_seeds in method_map.values() for s in m_seeds})
        reports_by_target[target] = {}
        for seed in seeds:
            runs = {method: m_seeds[seed] for method, m_seeds in method_map.items() if seed in m_seeds}
            reports_by_target[target][seed] = _make_report(
                runs,
                declaration_sha256=shas.get(target, f"{target}_sha_" + "0" * 50),
                evaluation_seed=eval_seed,
            )
    return reports_by_target


# ---------------------------------------------------------------------------
# Test suites
# ---------------------------------------------------------------------------

class TestControlPoliciesAndLocks(unittest.TestCase):
    def test_fixed_two_and_planner_two_always_legal_and_respect_budget_1(self) -> None:
        cfg = load_config()
        settings = build_settings(cfg)

        for target_key in ("y", "y-risk"):
            design = build_design(target_key, cfg)
            # Use fast backend purely for lightweight observation-level unit check
            with FabricationEnv(design, settings, manual=False, backend="fast") as env:
                greedy = baseline("greedy", seed=0)
                planner = baseline("planner", seed=0)

                for ep_seed in (101, 211, 307):
                    obs, _ = env.reset(seed=ep_seed)
                    # Normal budget (>= 2 exposure left): dose must be 2, slot/dir match base
                    for ctrl, base_fn, contract_fn in (
                        (fixed_two, greedy, contract_fixed_two),
                        (planner_two, planner, contract_planner_two),
                    ):
                        act = ctrl(obs)
                        legal = legal_actions(obs)
                        self.assertIn(act, legal)
                        self.assertEqual(act, contract_fn(obs))
                        slot, direction, dose = decode_action(act)
                        b_slot, b_dir, _ = decode_action(int(base_fn(obs)))
                        self.assertEqual((slot, direction), (b_slot, b_dir))
                        self.assertEqual(dose, 2)

                    # Edge case: remaining exposure == 1 -> dose MUST drop to 1 and be legal
                    low_obs = copy.deepcopy(obs)
                    low_obs["budget"] = np.array([int(obs["budget"][0]), 1], dtype=np.int32)
                    # Mask out all dose 2 and dose 3 actions just like FabricationEnv does
                    mask_3d = low_obs["action_mask"].reshape(-1, 3, 3).copy()
                    mask_3d[:, :, 1:] = 0
                    low_obs["action_mask"] = mask_3d.ravel()

                    for ctrl, base_fn, contract_fn in (
                        (fixed_two, greedy, contract_fixed_two),
                        (planner_two, planner, contract_planner_two),
                    ):
                        act = ctrl(low_obs)
                        legal = legal_actions(low_obs)
                        self.assertIn(act, legal)
                        self.assertEqual(act, contract_fn(low_obs))
                        slot, direction, dose = decode_action(act)
                        b_slot, b_dir, _ = decode_action(int(base_fn(low_obs)))
                        self.assertEqual((slot, direction), (b_slot, b_dir))
                        self.assertEqual(dose, 1)

                    # Defensive mask check: if dose 2 is explicitly masked out even when budget >= 2
                    masked_obs = copy.deepcopy(obs)
                    g_slot, g_dir, _ = decode_action(int(greedy(obs)))
                    dose2_act = encode_action(g_slot, g_dir, 2)
                    masked_obs["action_mask"][dose2_act] = 0
                    act_fallback = fixed_two(masked_obs)
                    self.assertIn(act_fallback, legal_actions(masked_obs))

    def test_dev_plan_hash_prefixes_match_swarm_plan(self) -> None:
        cfg = load_config()
        dev_eps = int(cfg["dev"]["episodes"])
        for target_key, expected_prefix in (("y", "4c4d931717a1"), ("y-risk", "4113b2926037")):
            plan = make_evaluation_plan(target_key, episodes=dev_eps, cfg=cfg)
            check = verify_dev_plan_hash(target_key, plan, strict=True)
            self.assertEqual(check["actual_prefix"], expected_prefix)
            self.assertTrue(check["matches"])

    def test_final_seed_lock_enforcement(self) -> None:
        # 1. Missing selection record / null seed
        with self.assertRaises(FinalTestLockedError):
            validate_final_seed(None, None)

        # 2. Selection record still has final_seed = None
        locked_rec = {
            "frozen": True,
            "selected_model": "dose_q",
            "selected_reward": "shaped",
            "final_seed": None,
        }
        with self.assertRaises(FinalTestLockedError):
            validate_final_seed(None, locked_rec)

        # 3. Selection record not frozen
        unfrozen_rec = {
            "frozen": False,
            "selected_model": "dose_q",
            "selected_reward": "shaped",
            "final_seed": 99988877,
        }
        with self.assertRaises(FinalTestLockedError):
            validate_final_seed(99988877, unfrozen_rec)

        # 4. Seed collides with dev/train/pilot seed
        for reserved in (17, 71, 72, 101, 211, 307, 9182, 2601215, 3615101):
            rec = {
                "frozen": True,
                "selected_model": "dose_q",
                "selected_reward": "shaped",
                "final_seed": reserved,
            }
            with self.assertRaises(FinalTestLockedError):
                validate_final_seed(reserved, rec)

        # 5. Mismatched explicit seed vs record
        valid_seed = generate_fresh_final_seed()
        self.assertNotIn(valid_seed, DEFAULT_FORBIDDEN_FINAL_SEEDS)
        valid_rec = {
            "frozen": True,
            "selected_model": "dose_q",
            "selected_reward": "shaped",
            "final_seed": valid_seed,
        }
        with self.assertRaises(FinalTestLockedError):
            validate_final_seed(valid_seed + 1, valid_rec)

        # 6. Valid unlocked frozen record passes
        self.assertEqual(validate_final_seed(valid_seed, valid_rec), valid_seed)
        self.assertEqual(validate_final_seed(None, valid_rec), valid_seed)

        # 7. evaluate_target_seed_bundle refuses final phase while locked
        with self.assertRaises(FinalTestLockedError):
            evaluate_target_seed_bundle("y", {"dose_q/shaped": fixed_two}, phase="final")

        # 8. evaluate_target_seed_bundle refuses non-hybrid for dev/final
        with self.assertRaises(ValueError):
            evaluate_target_seed_bundle(
                "y", {"dose_q/shaped": fixed_two}, phase="dev", backend="fast", episodes=2
            )

    def test_single_call_bundle_evaluation_lightweight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bundle_out"
            report = evaluate_target_seed_bundle(
                "y",
                {"dose_q/shaped": fixed_two, "exposure/shaped": planner_two},
                phase="custom",
                train_seed=101,
                eval_seed=424242,
                episodes=2,
                backend="fast",
                output_dir=out_dir,
                export_html=False,
            )
            self.assertEqual(report["evaluation_seed"], 424242)
            self.assertEqual(report["primary_policy_name"], "dose_q/shaped")
            self.assertEqual(report["policy_aliases"], {"policy": "dose_q/shaped"})
            # All 3 baselines + 2 comparators + 2 candidates must be present
            for expected_key in ("policy", "exposure/shaped", "fixed_two", "planner_two", *BASELINES):
                self.assertIn(expected_key, report["runs"])
                self.assertEqual(len(report["runs"][expected_key]), 2)
            self.assertTrue((out_dir / "report.json").is_file())
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertTrue((out_dir / "evaluation-plan.json").is_file())

            # Pairing verification succeeds on the output report
            pairing = verify_bundle_pairing({"y": {101: report}})
            self.assertEqual(pairing["episodes_per_target"], 2)


class TestPairingVerification(unittest.TestCase):
    def _valid_two_target_bundle(self) -> dict[str, dict[int, dict]]:
        starts = _base_starts(4)
        specs: dict[str, dict[str, dict[int, list[dict]]]] = {}
        for target in ("y", "y-risk"):
            specs[target] = {}
            for method in ("dose_q/shaped", "fixed_two"):
                specs[target][method] = {}
                for seed in (101, 211):
                    specs[target][method][seed] = [
                        _make_episode(ep_seed, init, complete=True)
                        for ep_seed, init in starts
                    ]
        return _build_synthetic_bundle(specs)

    def test_valid_bundle_passes(self) -> None:
        bundle = self._valid_two_target_bundle()
        info = verify_bundle_pairing(bundle)
        self.assertEqual(info["episodes_per_target"], 4)
        self.assertEqual(info["distinct_starts"], 3)  # start[0] == start[3]
        self.assertEqual(info["evaluation_seed"], 3615101)

    def test_swapped_episodes_within_target_method_raises(self) -> None:
        bundle = self._valid_two_target_bundle()
        eps = bundle["y"][101]["runs"]["fixed_two"]
        eps[0], eps[1] = eps[1], eps[0]  # Deliberate swap!
        with self.assertRaises(PairingError):
            verify_bundle_pairing(bundle)
        with self.assertRaises(PairingError):
            build_comparison_tables(bundle)

    def test_swapped_episodes_within_target_across_seeds_raises(self) -> None:
        bundle = self._valid_two_target_bundle()
        for method in bundle["y"][211]["runs"]:
            eps = bundle["y"][211]["runs"][method]
            eps[1], eps[2] = eps[2], eps[1]  # Swapped in seed 211 vs seed 101
        with self.assertRaises(PairingError):
            verify_bundle_pairing(bundle)

    def test_swapped_episodes_across_targets_raises(self) -> None:
        bundle = self._valid_two_target_bundle()
        for seed in bundle["y-risk"]:
            for method in bundle["y-risk"][seed]["runs"]:
                eps = bundle["y-risk"][seed]["runs"][method]
                eps[0], eps[2] = eps[2], eps[0]  # Swapped on y-risk vs y
        with self.assertRaises(PairingError):
            verify_bundle_pairing(bundle)

    def test_mismatched_sha_or_eval_seed_or_missing_episode_raises(self) -> None:
        bundle = self._valid_two_target_bundle()
        b_sha = copy.deepcopy(bundle)
        b_sha["y"][211]["declaration_sha256"] = "deadbeef" * 8
        with self.assertRaises(PairingError):
            verify_bundle_pairing(b_sha)

        b_seed = copy.deepcopy(bundle)
        b_seed["y-risk"][101]["evaluation_seed"] = 9999999
        with self.assertRaises(PairingError):
            verify_bundle_pairing(b_seed)

        b_len = copy.deepcopy(bundle)
        b_len["y"][101]["runs"]["fixed_two"].pop()
        with self.assertRaises(PairingError):
            verify_bundle_pairing(b_len)


class TestSelectionRule(unittest.TestCase):
    def _make_family_episodes(
        self,
        starts: list[tuple[int, list[int]]],
        n_complete: int,
        *,
        n_damage: int = 0,
        exposure: int = 8,
        actions: int = 4,
        illegal_at: int | None = None,
        policy_error_at: int | None = None,
    ) -> list[dict]:
        eps = []
        for idx, (ep_seed, init) in enumerate(starts):
            is_illegal = illegal_at == idx
            is_err = policy_error_at == idx
            valid = not (is_illegal or is_err)
            complete = valid and (idx < n_complete)
            dmg = 1 if (valid and idx < n_damage) else 0
            eps.append(
                _make_episode(
                    ep_seed,
                    init,
                    complete=complete,
                    valid=valid,
                    damage_events=dmg,
                    exposure=exposure,
                    actions=actions,
                    termination="policy_error" if is_err else ("invalid" if is_illegal else None),
                    invalid_reason="PolicyError" if is_err else ("Illegal action" if is_illegal else None),
                    invalid_actions=1 if is_illegal else 0,
                )
            )
        return eps

    def test_disqualification_illegal_missing_seed_zero_builds_and_fallback(self) -> None:
        starts = _base_starts(6)
        seeds = [101, 211, 307]
        planned_models = {
            "dose_q": ["shaped", "sparse"],
            "route_q": ["shaped", "sparse"],
            "joint_sarsa": ["shaped", "sparse"],
            "exposure": ["shaped"],
        }

        specs: dict[str, dict[str, dict[int, list[dict]]]] = {"y": {}, "y-risk": {}}
        for target in ("y", "y-risk"):
            specs[target]["fixed_two"] = {s: self._make_family_episodes(starts, 4) for s in seeds}
            # exposure has 6/6 builds (highest!), MUST NOT beat surviving custom model
            specs[target]["exposure/shaped"] = {s: self._make_family_episodes(starts, 6) for s in seeds}

            # dose_q: valid custom family, 5/6 on shaped, 3/6 on sparse
            specs[target]["dose_q/shaped"] = {s: self._make_family_episodes(starts, 5) for s in seeds}
            specs[target]["dose_q/sparse"] = {s: self._make_family_episodes(starts, 3) for s in seeds}

            # route_q: 6/6 on shaped, BUT 1 illegal action on y-risk seed 307 sparse -> whole family disqualified!
            specs[target]["route_q/shaped"] = {s: self._make_family_episodes(starts, 6) for s in seeds}
            specs[target]["route_q/sparse"] = {
                s: self._make_family_episodes(
                    starts, 4, illegal_at=0 if (target == "y-risk" and s == 307) else None
                )
                for s in seeds
            }

            # joint_sarsa: 0 builds on y (even if it has builds on y-risk) -> disqualified!
            specs[target]["joint_sarsa/shaped"] = {
                s: self._make_family_episodes(starts, 0 if target == "y" else 3) for s in seeds
            }
            specs[target]["joint_sarsa/sparse"] = {
                s: self._make_family_episodes(starts, 0) for s in seeds
            }

        bundle = _build_synthetic_bundle(specs)
        res = select_winning_policy(
            bundle,
            planned_targets=("y", "y-risk"),
            planned_seeds=seeds,
            planned_models=planned_models,
        )
        self.assertFalse(res["used_fallback"])
        self.assertEqual(res["selected_model"], "dose_q")
        self.assertEqual(res["selected_reward"], "shaped")
        self.assertIn("route_q", res["disqualified_families"])
        self.assertIn("joint_sarsa", res["disqualified_families"])
        self.assertEqual(res["surviving_custom_families"], ["dose_q"])

        # Now drop seed 307 from dose_q -> ALL custom families disqualified -> fallback to exposure!
        bundle_missing = copy.deepcopy(bundle)
        del bundle_missing["y"][307]["runs"]["dose_q/sparse"]
        res_fallback = select_winning_policy(
            bundle_missing,
            planned_targets=("y", "y-risk"),
            planned_seeds=seeds,
            planned_models=planned_models,
        )
        self.assertTrue(res_fallback["used_fallback"])
        self.assertEqual(res_fallback["selected_model"], "exposure")
        self.assertEqual(res_fallback["selected_reward"], "shaped")
        self.assertIn("dose_q", res_fallback["disqualified_families"])

        # Unloadable checkpoint via fit_records disqualifies dose_q as well
        fit_records = {}
        for tgt in ("y", "y-risk"):
            for m, rwds in planned_models.items():
                for r in rwds:
                    for s in seeds:
                        fit_records[(tgt, m, r, s)] = {"status": "complete", "checkpoint_loadable": True}
        fit_records[("y", "dose_q", "shaped", 211)]["checkpoint_loadable"] = False
        res_ckpt = select_winning_policy(
            bundle,
            planned_targets=("y", "y-risk"),
            planned_seeds=seeds,
            planned_models=planned_models,
            fit_records=fit_records,
        )
        self.assertTrue(res_ckpt["used_fallback"])
        self.assertIn("dose_q", res_ckpt["disqualified_families"])

    def test_exact_tie_breaking_order(self) -> None:
        starts = _base_starts(6)
        seeds = [101, 211, 307]
        planned_models = {
            "dose_q": ["damage8", "shaped"],
            "route_q": ["damage8", "shaped"],
            "joint_sarsa": ["shaped"],
        }

        # All candidates tie on completion_rate = 4/6 on y:
        # 1) joint_sarsa/shaped: damage=2/6 -> loses on damage tie-breaker
        # 2) route_q/shaped: damage=1/6, exposure=10 -> loses on exposure tie-breaker
        # 3) route_q/damage8: damage=1/6, exposure=8, actions=5 -> loses on actions tie-breaker
        # 4) dose_q/shaped: damage=1/6, exposure=8, actions=4 -> ties with dose_q/damage8 on all metrics
        # 5) dose_q/damage8: damage=1/6, exposure=8, actions=4 -> wins alphabetically ("damage8" < "shaped")!
        specs = {
            "y": {
                "joint_sarsa/shaped": {
                    s: self._make_family_episodes(starts, 4, n_damage=2, exposure=6, actions=3) for s in seeds
                },
                "route_q/shaped": {
                    s: self._make_family_episodes(starts, 4, n_damage=1, exposure=10, actions=3) for s in seeds
                },
                "route_q/damage8": {
                    s: self._make_family_episodes(starts, 4, n_damage=1, exposure=8, actions=5) for s in seeds
                },
                "dose_q/shaped": {
                    s: self._make_family_episodes(starts, 4, n_damage=1, exposure=8, actions=4) for s in seeds
                },
                "dose_q/damage8": {
                    s: self._make_family_episodes(starts, 4, n_damage=1, exposure=8, actions=4) for s in seeds
                },
            }
        }
        bundle = _build_synthetic_bundle(specs)
        res = select_winning_policy(
            bundle,
            planned_targets=("y",),
            planned_seeds=seeds,
            planned_models=planned_models,
        )
        ranking_methods = [r["method"] for r in res["ranking"]]
        self.assertEqual(
            ranking_methods,
            [
                "dose_q/damage8",
                "dose_q/shaped",
                "route_q/damage8",
                "route_q/shaped",
                "joint_sarsa/shaped",
            ],
        )
        self.assertEqual((res["selected_model"], res["selected_reward"]), ("dose_q", "damage8"))


class TestPairedStatsBootstrapAndExports(unittest.TestCase):
    def test_valid_vs_all_trial_denominators_and_paired_diffs(self) -> None:
        starts = _base_starts(5)
        # Candidate:
        # ep0: complete (actions=3, exposure=9)
        # ep1: complete (actions=5, exposure=7)
        # ep2: complete (actions=4, exposure=8) -> fixed_two failed
        # ep3: failed valid with damage (actions=2, exposure=6, accuracy=50%)
        # ep4: INVALID unstable (actions=1, exposure=2, accuracy=25%) -> excluded from valid means, included in completion denom!
        cand = [
            _make_episode(starts[0][0], starts[0][1], complete=True, actions=3, exposure=9, accuracy_pct=100.0),
            _make_episode(starts[1][0], starts[1][1], complete=True, actions=5, exposure=7, accuracy_pct=100.0),
            _make_episode(starts[2][0], starts[2][1], complete=True, actions=4, exposure=8, accuracy_pct=100.0),
            _make_episode(starts[3][0], starts[3][1], complete=False, damage_events=1, actions=2, exposure=6, accuracy_pct=50.0),
            _make_episode(
                starts[4][0], starts[4][1], complete=False, valid=False, actions=1, exposure=2,
                accuracy_pct=25.0, termination="unstable", invalid_reason="MD bond instability",
            ),
        ]
        # fixed_two:
        # ep0: complete (actions=4, exposure=8)
        # ep1: complete (actions=4, exposure=8)
        # ep2: failed valid
        # ep3: complete (actions=4, exposure=8) -> only_fixed_two_completed
        # ep4: failed valid
        ref = [
            _make_episode(starts[0][0], starts[0][1], complete=True, actions=4, exposure=8),
            _make_episode(starts[1][0], starts[1][1], complete=True, actions=4, exposure=8),
            _make_episode(starts[2][0], starts[2][1], complete=False, actions=6, exposure=12),
            _make_episode(starts[3][0], starts[3][1], complete=True, actions=4, exposure=8),
            _make_episode(starts[4][0], starts[4][1], complete=False, actions=6, exposure=12),
        ]

        summ = summarize_episode_list(cand)
        self.assertEqual(summ["episodes"], 5)
        self.assertEqual(summ["valid_episodes"], 4)
        self.assertEqual(summ["invalid_episodes"], 1)
        self.assertEqual(summ["invalid_reasons"], {"MD bond instability": 1})
        self.assertEqual(summ["distinct_starts"], 4)  # starts[0] == starts[3]
        # Exact completions divided by ALL 5 trials
        self.assertAlmostEqual(summ["completion_rate"], 3.0 / 5.0)
        # Damage rate, occupancy, exposure, actions over VALID 4 trials ONLY
        self.assertAlmostEqual(summ["damage_rate"], 1.0 / 4.0)
        self.assertAlmostEqual(summ["target_occupancy_pct"], (100.0 + 100.0 + 100.0 + 50.0) / 4.0)
        self.assertAlmostEqual(summ["exposure_mean"], (9 + 7 + 8 + 6) / 4.0)
        self.assertAlmostEqual(summ["actions_mean"], (3 + 5 + 4 + 2) / 4.0)

        paired = paired_comparison_episodes(cand, ref)
        self.assertEqual(paired["both_completed"], 2)
        self.assertEqual(paired["only_candidate_completed"], 1)
        self.assertEqual(paired["only_fixed_two_completed"], 1)
        self.assertEqual(paired["neither_completed"], 1)
        # On both_completed (ep0, ep1): action diffs = (3-4, 5-4) = (-1, +1) -> mean 0.0
        # exposure diffs = (9-8, 7-8) = (+1, -1) -> mean 0.0
        self.assertAlmostEqual(paired["mean_action_diff"], 0.0)
        self.assertAlmostEqual(paired["mean_exposure_diff"], 0.0)

    def test_paired_bootstrap_ci_multi_seed_exactness(self) -> None:
        starts = _base_starts(6)
        # 3 training seeds, 6 episodes each
        # fixed_two completes episodes [0, 1, 2] on all seeds (rate = 0.5)
        # candidate completes:
        #   seed 0: [0, 1, 2, 3]     -> diffs = [0, 0, 0, +1,  0,  0]
        #   seed 1: [0, 1, 2, 3, 4]  -> diffs = [0, 0, 0, +1, +1,  0]
        #   seed 2: [0, 1, 3, 4, 5]  -> diffs = [0, 0, -1, +1, +1, +1]
        # Per-episode mean diff across seeds: [0, 0, -1/3, +1, +2/3, +1/3]
        # Overall point estimate = (0 + 0 - 1/3 + 1 + 2/3 + 1/3) / 6 = (5/3)/6 = 5/18
        ref_by_seed = [
            [_make_episode(s, init, complete=(i in (0, 1, 2))) for i, (s, init) in enumerate(starts)]
            for _ in range(3)
        ]
        cand_sets = [{0, 1, 2, 3}, {0, 1, 2, 3, 4}, {0, 1, 3, 4, 5}]
        cand_by_seed = [
            [_make_episode(s, init, complete=(i in done_set)) for i, (s, init) in enumerate(starts)]
            for done_set in cand_sets
        ]

        boot1 = paired_bootstrap_completion_ci(cand_by_seed, ref_by_seed, n_resamples=5000, bootstrap_seed=12345)
        boot2 = paired_bootstrap_completion_ci(cand_by_seed, ref_by_seed, n_resamples=5000, bootstrap_seed=12345)
        self.assertEqual(boot1, boot2)  # Deterministic!
        self.assertAlmostEqual(boot1["point_estimate"], 5.0 / 18.0, places=12)
        self.assertEqual(boot1["n_resamples"], 5000)
        self.assertEqual(boot1["n_episodes"], 6)
        self.assertEqual(boot1["n_seeds"], 3)
        self.assertLessEqual(boot1["ci_low"], boot1["point_estimate"])
        self.assertLessEqual(boot1["point_estimate"], boot1["ci_high"])

        # Brute-force independent check keeping all seeds together per episode index
        rng = np.random.default_rng(12345)
        idx = rng.integers(0, 6, size=(5000, 6))
        d_mat = np.array(
            [[(1.0 if i in done_set else 0.0) - (1.0 if i in (0, 1, 2) else 0.0) for i in range(6)]
             for done_set in cand_sets]
        )
        # For each resample b, select columns idx[b] across ALL 3 seeds and average all 3*6 entries
        manual_means = np.array([d_mat[:, row].mean() for row in idx])
        lo, hi = np.percentile(manual_means, [2.5, 97.5])
        self.assertAlmostEqual(boot1["ci_low"], float(lo), places=12)
        self.assertAlmostEqual(boot1["ci_high"], float(hi), places=12)

        # Identical policies -> exact [0, 0] CI
        zero_boot = paired_bootstrap_completion_ci(ref_by_seed, ref_by_seed, n_resamples=5000, bootstrap_seed=12345)
        self.assertEqual((zero_boot["point_estimate"], zero_boot["ci_low"], zero_boot["ci_high"]), (0.0, 0.0, 0.0))

    def test_failure_analysis_site11_and_exports(self) -> None:
        starts = _base_starts(3)
        # ep0: candidate succeeds damage-free in 3 actions vs fixed_two 4 actions
        # ep1: candidate fails with damage at sensitive site 11 (dose 3) while fixed_two completes (dose 2)
        # ep2: both fail
        cand_eps = [
            _make_episode(starts[0][0], starts[0][1], complete=True, actions=3, exposure=7),
            _make_episode(
                starts[1][0],
                starts[1][1],
                complete=False,
                damage_events=1,
                actions=2,
                exposure=5,
                termination="synthetic_damage",
                frames=[
                    {"sites": starts[1][1], "action": None, "event": "initial", "exposure": 0},
                    {
                        "sites": starts[1][1],
                        "action": 11,
                        "event": "damage",
                        "origin": 10,
                        "requested_site": 11,
                        "focus": 11,
                        "landing": None,
                        "requested_exposure": 3,
                        "exposure": 5,
                    },
                ],
            ),
            _make_episode(starts[2][0], starts[2][1], complete=False, actions=18, exposure=30),
        ]
        ref_eps = [
            _make_episode(starts[0][0], starts[0][1], complete=True, actions=4, exposure=8),
            _make_episode(
                starts[1][0],
                starts[1][1],
                complete=True,
                actions=3,
                exposure=6,
                frames=[
                    {"sites": starts[1][1], "action": None, "event": "initial", "exposure": 0},
                    {
                        "sites": [3, 11, 12, 13],
                        "action": 10,
                        "event": "exchange",
                        "origin": 10,
                        "requested_site": 11,
                        "focus": 11,
                        "landing": 11,
                        "requested_exposure": 2,
                        "exposure": 6,
                    },
                ],
            ),
            _make_episode(starts[2][0], starts[2][1], complete=False, actions=18, exposure=32),
        ]

        analysis = analyze_episodes(cand_eps, ref_eps, target_name="y-risk")
        self.assertEqual(analysis["representative_success"]["episode_index"], 0)
        self.assertEqual(analysis["representative_failure"]["episode_index"], 1)
        self.assertEqual(len(analysis["site_11_sensitivity_cases"]), 1)
        self.assertEqual(len(analysis["site_11_divergent_damage_cases"]), 1)

        # End-to-end table + CSV + Markdown export
        bundle = _build_synthetic_bundle(
            {
                "y-risk": {
                    "dose_q/shaped": {101: cand_eps, 211: cand_eps},
                    "fixed_two": {101: ref_eps, 211: ref_eps},
                }
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = export_all_comparison_artifacts(bundle, tmp, bootstrap_resamples=500, bootstrap_seed=42)
            self.assertTrue(Path(artifacts["summary_csv"]).is_file())
            self.assertTrue(Path(artifacts["per_seed_csv"]).is_file())
            self.assertTrue(Path(artifacts["markdown"]).is_file())
            self.assertTrue(Path(artifacts["json"]).is_file())

            with Path(artifacts["summary_csv"]).open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 2)
            md = Path(artifacts["markdown"]).read_text(encoding="utf-8")
            self.assertIn("dose_q/shaped", md)
            self.assertIn("fixed_two", md)
            self.assertIn("95% Bootstrap CI", md)


if __name__ == "__main__":
    unittest.main()
