"""Pairing verification, policy selection, paired statistics, bootstrap CIs, failure analysis, and table exports."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .contract import CUSTOM_MODELS, MODEL_REGISTRY, load_config, write_json_atomic

DEFAULT_BOOTSTRAP_RESAMPLES = 5000
DEFAULT_BOOTSTRAP_SEED = 20261215
CONTROL_METHODS: frozenset[str] = frozenset({"random", "greedy", "dose_aware", "planner", "fixed_two", "planner_two"})


class PairingError(ValueError):
    """Raised immediately when episode pairing, seeds, or plan hashes do not match."""


class SelectionError(ValueError):
    """Raised when no eligible model family survives selection criteria."""


# ---------------------------------------------------------------------------
# Method name parsing & report normalization
# ---------------------------------------------------------------------------

def parse_method_name(method: str) -> tuple[str, str]:
    """Split a canonical method name into ``(model, reward)``.

    Examples:
        ``"dose_q/shaped"`` -> ``("dose_q", "shaped")``
        ``"exposure/shaped"`` -> ``("exposure", "shaped")``
        ``"exposure"`` -> ``("exposure", "shaped")``
        ``"fixed_two"`` -> ``("fixed_two", "")``
    """
    if "/" in method:
        model, reward = method.split("/", 1)
        return model.strip(), reward.strip()
    if ":" in method:
        model, reward = method.split(":", 1)
        return model.strip(), reward.strip()
    if method == "exposure":
        return "exposure", "shaped"
    return method.strip(), ""


def format_method_name(model: str, reward: str = "") -> str:
    """Format canonical method name from ``(model, reward)``."""
    return f"{model}/{reward}" if reward else model


def normalize_report_runs(report: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return ``method_name -> episodes`` resolving any ``'policy'`` alias."""
    runs = report.get("runs")
    if not isinstance(runs, Mapping) or not runs:
        raise PairingError("Report is missing a non-empty 'runs' mapping")

    aliases: dict[str, str] = {}
    if isinstance(report.get("policy_aliases"), Mapping):
        aliases.update({str(k): str(v) for k, v in report["policy_aliases"].items()})
    primary_alias = (
        aliases.get("policy")
        or report.get("primary_policy_name")
        or (report.get("training", {}).get("primary_policy_name") if isinstance(report.get("training"), Mapping) else None)
    )
    if primary_alias and "policy" in runs:
        aliases["policy"] = str(primary_alias)

    normalized: dict[str, list[dict[str, Any]]] = {}
    for raw_name, episodes in runs.items():
        canonical = aliases.get(raw_name, raw_name)
        if canonical in normalized:
            raise PairingError(f"Duplicate method name {canonical!r} after resolving report aliases")
        if not isinstance(episodes, list) or not episodes:
            raise PairingError(f"Method {canonical!r} has an empty or invalid episode list")
        normalized[canonical] = episodes
    return normalized


# ---------------------------------------------------------------------------
# Pairing verification (within target and across targets)
# ---------------------------------------------------------------------------

def extract_episode_pairs(episodes: Sequence[Mapping[str, Any]], *, label: str = "") -> list[tuple[int, tuple[int, ...]]]:
    """Extract the ordered list of ``(episode_seed, initial_sites_tuple)`` pairs."""
    pairs: list[tuple[int, tuple[int, ...]]] = []
    for idx, ep in enumerate(episodes):
        if "episode_seed" not in ep or "initial" not in ep:
            raise PairingError(f"Missing 'episode_seed' or 'initial' in {label or 'report'} episode[{idx}]")
        seed = ep["episode_seed"]
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            # Accept numeric strings exported from report_html only if lossless? No: require int.
            raise PairingError(f"Non-integer episode_seed in {label or 'report'} episode[{idx}]: {seed!r}")
        initial = tuple(int(site) for site in ep["initial"])
        pairs.append((int(seed), initial))
    return pairs


def verify_report_pairing(
    report: Mapping[str, Any],
    *,
    expected_sha256: str | None = None,
    expected_seed: int | None = None,
    expected_pairs: Sequence[tuple[int, tuple[int, ...]]] | None = None,
    label: str = "report",
) -> dict[str, Any]:
    """Verify declaration hash, evaluation seed, and exact ordered episode pairing inside one report."""
    sha = report.get("declaration_sha256")
    if not isinstance(sha, str) or not sha:
        raise PairingError(f"{label}: missing declaration_sha256")
    if expected_sha256 is not None and sha != expected_sha256:
        raise PairingError(
            f"{label}: declaration_sha256 mismatch: expected {expected_sha256}, got {sha}"
        )

    eval_seed = report.get("evaluation_seed")
    if isinstance(eval_seed, bool) or not isinstance(eval_seed, (int, np.integer)):
        raise PairingError(f"{label}: missing or non-integer evaluation_seed: {eval_seed!r}")
    eval_seed = int(eval_seed)
    if expected_seed is not None and eval_seed != expected_seed:
        raise PairingError(
            f"{label}: evaluation_seed mismatch: expected {expected_seed}, got {eval_seed}"
        )

    runs = normalize_report_runs(report)
    ref_pairs: list[tuple[int, tuple[int, ...]]] | None = list(expected_pairs) if expected_pairs is not None else None
    ref_source = "expected reference"

    for method_name, episodes in runs.items():
        pairs = extract_episode_pairs(episodes, label=f"{label}:{method_name}")
        if ref_pairs is None:
            ref_pairs = pairs
            ref_source = f"{label}:{method_name}"
            continue
        if len(pairs) != len(ref_pairs):
            raise PairingError(
                f"{label}:{method_name}: episode count mismatch ({len(pairs)} vs {len(ref_pairs)} in {ref_source})"
            )
        for idx, (actual, expected) in enumerate(zip(pairs, ref_pairs)):
            if actual != expected:
                raise PairingError(
                    f"{label}:{method_name}: episode[{idx}] pairing mismatch vs {ref_source}: "
                    f"got (seed={actual[0]}, initial={list(actual[1])}), "
                    f"expected (seed={expected[0]}, initial={list(expected[1])})"
                )

    assert ref_pairs is not None
    return {
        "declaration_sha256": sha,
        "evaluation_seed": eval_seed,
        "episodes": len(ref_pairs),
        "distinct_starts": len({init for _, init in ref_pairs}),
        "episode_pairs": ref_pairs,
        "methods": list(runs.keys()),
    }


def verify_bundle_pairing(
    reports_by_target: Mapping[str, Mapping[int | str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Verify strict pairing within each target (across all methods & training seeds) and across targets.

    - Within each target: identical ``declaration_sha256``, ``evaluation_seed``, and ordered
      ``(episode_seed, initial)`` pairs across every method and training seed.
    - Across targets (e.g., ``y`` vs ``y-risk``): identical ``evaluation_seed`` and identical
      ordered ``(episode_seed, initial)`` pairs.

    Raises ``PairingError`` immediately on any swap, omission, or mismatch.
    """
    if not reports_by_target:
        raise PairingError("No target reports provided for pairing verification")

    global_eval_seed: int | None = None
    global_pairs: list[tuple[int, tuple[int, ...]]] | None = None
    global_ref_label: str = ""
    sha_by_target: dict[str, str] = {}
    seeds_by_target: dict[str, list[int]] = {}

    for target_key, seed_map in reports_by_target.items():
        if not isinstance(seed_map, Mapping) or not seed_map:
            raise PairingError(f"Target {target_key!r} has no training-seed reports")

        target_sha: str | None = None
        target_pairs: list[tuple[int, tuple[int, ...]]] | None = None
        target_eval_seed: int | None = None
        parsed_seeds: list[int] = []

        for train_seed, report in sorted(seed_map.items(), key=lambda kv: int(kv[0])):
            seed_int = int(train_seed)
            parsed_seeds.append(seed_int)
            label = f"target={target_key}/train_seed={seed_int}"
            info = verify_report_pairing(
                report,
                expected_sha256=target_sha,
                expected_seed=target_eval_seed if target_eval_seed is not None else global_eval_seed,
                expected_pairs=target_pairs if target_pairs is not None else global_pairs,
                label=label,
            )
            if target_sha is None:
                target_sha = info["declaration_sha256"]
            if target_eval_seed is None:
                target_eval_seed = info["evaluation_seed"]
            if target_pairs is None:
                target_pairs = info["episode_pairs"]

            if global_eval_seed is None:
                global_eval_seed = target_eval_seed
                global_pairs = target_pairs
                global_ref_label = label
            else:
                # Cross-target exact check (already checked via expected_pairs, re-assert explicitly)
                if target_eval_seed != global_eval_seed:
                    raise PairingError(
                        f"Cross-target evaluation_seed mismatch ({label} vs {global_ref_label}): "
                        f"{target_eval_seed} != {global_eval_seed}"
                    )
                if target_pairs != global_pairs:
                    raise PairingError(
                        f"Cross-target ordered (episode_seed, initial) mismatch ({label} vs {global_ref_label})"
                    )

        assert target_sha is not None
        sha_by_target[target_key] = target_sha
        seeds_by_target[target_key] = parsed_seeds

    assert global_pairs is not None and global_eval_seed is not None
    return {
        "evaluation_seed": global_eval_seed,
        "episodes_per_target": len(global_pairs),
        "distinct_starts": len({init for _, init in global_pairs}),
        "declaration_sha256_by_target": sha_by_target,
        "train_seeds_by_target": seeds_by_target,
        "episode_pairs": global_pairs,
    }


# ---------------------------------------------------------------------------
# Per-seed metrics & paired comparison vs fixed_two
# ---------------------------------------------------------------------------

def _mean_or_none(values: Sequence[float | int | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return float(np.mean(clean)) if clean else None


def _min_or_none(values: Sequence[float | int | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return float(np.min(clean)) if clean else None


def _max_or_none(values: Sequence[float | int | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return float(np.max(clean)) if clean else None


def summarize_episode_list(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute required metrics for one (target, method, seed) episode list.

    - Exact completion rate and damage-free completion rate divide by ALL declared trials.
    - Damage rate, target occupancy (``accuracy_pct``), exposure, and actions use VALID trials.
    - Efficiency ratios (``distance_per_action``, ``distance_per_exposure``) use completed valid trials.
    - Invalid trial reasons and distinct starting configurations are explicitly reported.
    """
    n = len(episodes)
    if n == 0:
        raise ValueError("Cannot summarize an empty episode list")

    metrics_rows = [ep["metrics"] for ep in episodes]
    valid_rows = [m for m in metrics_rows if bool(m["valid"])]
    invalid_rows = [m for m in metrics_rows if not bool(m["valid"])]

    invalid_reasons = Counter(
        str(m.get("invalid_reason") or m.get("termination") or "unknown")
        for m in invalid_rows
    )

    illegal_actions = sum(int(m.get("invalid_actions", 0)) for m in metrics_rows)
    invalid_terminations = sum(1 for m in metrics_rows if m.get("termination") == "invalid")
    policy_errors = sum(1 for m in metrics_rows if m.get("termination") == "policy_error")
    protected_violations = sum(int(m.get("protected_violations", 0)) for m in metrics_rows)
    unstable_episodes = sum(1 for m in metrics_rows if m.get("termination") == "unstable")

    exact_completions = sum(1 for m in metrics_rows if bool(m["exact_completion"]))
    damage_free_completions = sum(1 for m in metrics_rows if bool(m["damage_free_completion"]))
    distinct_starts = len({tuple(int(s) for s in ep["initial"]) for ep in episodes})

    n_valid = len(valid_rows)
    damage_trials = sum(1 for m in valid_rows if int(m["damage_events"]) > 0)
    damage_rate = (damage_trials / n_valid) if n_valid else None

    return {
        "episodes": n,
        "valid_episodes": n_valid,
        "invalid_episodes": n - n_valid,
        "invalid_reasons": dict(sorted(invalid_reasons.items())),
        "distinct_starts": distinct_starts,
        "exact_completions": exact_completions,
        "completion_rate": exact_completions / n,
        "damage_free_completions": damage_free_completions,
        "damage_free_completion_rate": damage_free_completions / n,
        "damage_trials": damage_trials,
        "damage_rate": damage_rate,
        "damage_events_mean": _mean_or_none([m["damage_events"] for m in valid_rows]),
        "target_occupancy_pct": _mean_or_none([m["accuracy_pct"] for m in valid_rows]),
        "accuracy_pct": _mean_or_none([m["accuracy_pct"] for m in valid_rows]),
        "exposure_mean": _mean_or_none([m["exposure"] for m in valid_rows]),
        "actions_mean": _mean_or_none([m["actions"] for m in valid_rows]),
        "progress_mean": _mean_or_none([m.get("progress") for m in valid_rows]),
        "distance_per_action": _mean_or_none([m.get("distance_per_action") for m in valid_rows]),
        "distance_per_exposure": _mean_or_none([m.get("distance_per_exposure") for m in valid_rows]),
        "illegal_actions": max(illegal_actions, invalid_terminations),
        "policy_errors": policy_errors,
        "protected_violations": protected_violations,
        "unstable_episodes": unstable_episodes,
    }


def paired_comparison_episodes(
    candidate_episodes: Sequence[Mapping[str, Any]],
    reference_episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute paired completion counts and action/exposure diffs on jointly completed trials.

    Sign convention:
      - ``mean_action_diff = mean(candidate_actions - reference_actions)`` on ``both_completed`` trials
        (negative means the candidate used fewer actions than the reference).
      - ``mean_exposure_diff = mean(candidate_exposure - reference_exposure)`` on ``both_completed`` trials
        (negative means the candidate used less beam exposure than the reference).
    """
    cand_pairs = extract_episode_pairs(candidate_episodes, label="candidate")
    ref_pairs = extract_episode_pairs(reference_episodes, label="reference")
    if cand_pairs != ref_pairs:
        raise PairingError("Candidate and reference episode lists are not identically paired")

    both_action_diffs: list[float] = []
    both_exposure_diffs: list[float] = []
    cand_both_actions: list[float] = []
    ref_both_actions: list[float] = []
    cand_both_exposure: list[float] = []
    ref_both_exposure: list[float] = []

    only_cand = 0
    only_ref = 0
    neither = 0

    for c_ep, r_ep in zip(candidate_episodes, reference_episodes):
        cm, rm = c_ep["metrics"], r_ep["metrics"]
        c_done = bool(cm["exact_completion"])
        r_done = bool(rm["exact_completion"])
        if c_done and r_done:
            ca, ra = float(cm["actions"]), float(rm["actions"])
            ce, re = float(cm["exposure"]), float(rm["exposure"])
            cand_both_actions.append(ca)
            ref_both_actions.append(ra)
            cand_both_exposure.append(ce)
            ref_both_exposure.append(re)
            both_action_diffs.append(ca - ra)
            both_exposure_diffs.append(ce - re)
        elif c_done and not r_done:
            only_cand += 1
        elif not c_done and r_done:
            only_ref += 1
        else:
            neither += 1

    both_count = len(both_action_diffs)
    return {
        "episodes": len(candidate_episodes),
        "both_completed": both_count,
        "only_candidate_completed": only_cand,
        "only_fixed_two_completed": only_ref,
        "neither_completed": neither,
        "candidate_actions_on_both_mean": float(np.mean(cand_both_actions)) if both_count else None,
        "fixed_two_actions_on_both_mean": float(np.mean(ref_both_actions)) if both_count else None,
        "mean_action_diff": float(np.mean(both_action_diffs)) if both_count else None,
        "candidate_exposure_on_both_mean": float(np.mean(cand_both_exposure)) if both_count else None,
        "fixed_two_exposure_on_both_mean": float(np.mean(ref_both_exposure)) if both_count else None,
        "mean_exposure_diff": float(np.mean(both_exposure_diffs)) if both_count else None,
    }


def paired_bootstrap_completion_ci(
    candidate_episodes_by_seed: Sequence[Sequence[Mapping[str, Any]]],
    reference_episodes_by_seed: Sequence[Sequence[Mapping[str, Any]]],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    resample_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute a 95% paired bootstrap CI for mean completion-rate difference vs ``fixed_two``.

    Follows SWARM_PLAN.md Phase 3 step 4:
      - Draw ``N`` episode indices with replacement ``n_resamples`` (default 5,000) times.
      - Keep all methods and training seeds together at each drawn episode index.
      - Compute the mean completion-rate difference (candidate - reference) for each draw.
      - Report the 2.5th and 97.5th percentiles.
    """
    if len(candidate_episodes_by_seed) != len(reference_episodes_by_seed) or not candidate_episodes_by_seed:
        raise PairingError("Bootstrap CI requires matching non-empty seed lists for candidate and reference")

    n_seeds = len(candidate_episodes_by_seed)
    n_episodes = len(candidate_episodes_by_seed[0])
    if n_episodes < 1:
        raise ValueError("Bootstrap CI requires at least one episode")

    ref_pairs = extract_episode_pairs(reference_episodes_by_seed[0], label="bootstrap_ref[0]")
    diff_matrix = np.empty((n_seeds, n_episodes), dtype=np.float64)

    for s_idx, (cand_eps, ref_eps) in enumerate(zip(candidate_episodes_by_seed, reference_episodes_by_seed)):
        c_pairs = extract_episode_pairs(cand_eps, label=f"bootstrap_cand[{s_idx}]")
        r_pairs = extract_episode_pairs(ref_eps, label=f"bootstrap_ref[{s_idx}]")
        if c_pairs != ref_pairs or r_pairs != ref_pairs:
            raise PairingError(f"Bootstrap seed index {s_idx} does not match reference episode pairing")
        c_done = np.fromiter((1.0 if ep["metrics"]["exact_completion"] else 0.0 for ep in cand_eps), dtype=np.float64, count=n_episodes)
        r_done = np.fromiter((1.0 if ep["metrics"]["exact_completion"] else 0.0 for ep in ref_eps), dtype=np.float64, count=n_episodes)
        diff_matrix[s_idx] = c_done - r_done

    # Keeping all training seeds together at each drawn episode index j gives
    # mean_{s, k} (c[s, idx[k]] - r[s, idx[k]]) == mean_k (mean_s d[s, idx[k]]).
    per_episode_mean_diff = diff_matrix.mean(axis=0)
    point_estimate = float(per_episode_mean_diff.mean())

    if resample_indices is None:
        rng = np.random.default_rng(bootstrap_seed)
        idx = rng.integers(0, n_episodes, size=(int(n_resamples), n_episodes))
    else:
        idx = np.asarray(resample_indices, dtype=np.intp)
        if idx.ndim != 2 or idx.shape[1] != n_episodes:
            raise ValueError(f"resample_indices must have shape (n_resamples, {n_episodes}), got {idx.shape}")

    boot_diffs = per_episode_mean_diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    return {
        "point_estimate": point_estimate,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_resamples": int(idx.shape[0]),
        "n_episodes": n_episodes,
        "n_seeds": n_seeds,
        "bootstrap_seed": int(bootstrap_seed),
    }


# ---------------------------------------------------------------------------
# Selection rule (Phase 3 Step 1)
# ---------------------------------------------------------------------------

def _round_sort_key(value: float | None, *, default: float = float("inf")) -> float:
    """Round floats to 12 decimal places to prevent IEEE-754 summation-order noise on exact ties."""
    if value is None or not np.isfinite(value):
        return default
    return round(float(value), 12)


def select_winning_policy(
    dev_reports_by_target: Mapping[str, Mapping[int | str, Mapping[str, Any]]],
    *,
    cfg: Mapping[str, Any] | None = None,
    planned_targets: Sequence[str] | None = None,
    planned_seeds: Sequence[int] | None = None,
    planned_models: Mapping[str, Sequence[str]] | None = None,
    custom_models: Sequence[str] = CUSTOM_MODELS,
    fallback_model: str = "exposure",
    fit_records: Mapping[tuple[str, str, str, int], Mapping[str, Any]] | None = None,
    allow_empty: bool = False,
) -> dict[str, Any]:
    """Apply the SWARM_PLAN.md Phase 3 Step 1 selection rule on development reports.

    Rules enforced strictly:
      1. Verify complete episode pairing across all methods, seeds, and targets first.
      2. Eligible custom families must have:
         - all planned fits present across planned targets, rewards, and training seeds
         - loadable checkpoints (verified via ``fit_records`` if supplied)
         - zero policy call errors across all evaluated episodes
         - zero illegal actions across all evaluated episodes (illegal action disqualifies the family)
         - at least 1 exact build on target ``"y"``
      3. Only allow ``exposure`` if ZERO custom model families survive step 1 (fallback mode).
      4. Rank eligible ``(model, reward)`` pairs on target ``"y"`` across all training seeds by:
         (a) higher mean exact completion rate
         (b) lower mean damage rate
         (c) lower mean exposure
         (d) fewer mean actions
         (e) ``(model, reward)`` name alphabetically
      5. Never rank different reward functions by raw return.
    """
    pairing = verify_bundle_pairing(dev_reports_by_target)
    if "y" not in dev_reports_by_target:
        raise SelectionError("Development reports must include primary target 'y'")

    resolved_cfg = cfg if cfg is not None else load_config()
    targets_required = list(planned_targets) if planned_targets is not None else list(dev_reports_by_target.keys())
    seeds_required = (
        [int(s) for s in planned_seeds]
        if planned_seeds is not None
        else [int(s) for s in resolved_cfg["train"]["seeds"]]
    )
    models_spec: dict[str, list[str]] = (
        {m: list(r) for m, r in planned_models.items()}
        if planned_models is not None
        else {m: list(r) for m, r in resolved_cfg["models"].items()}
    )

    # Normalize all reports into target -> seed -> method -> episodes
    norm_reports: dict[str, dict[int, dict[str, list[dict[str, Any]]]]] = {}
    for tgt, seed_map in dev_reports_by_target.items():
        norm_reports[tgt] = {int(s): normalize_report_runs(rep) for s, rep in seed_map.items()}

    def _evaluate_family(model_name: str) -> tuple[bool, list[str], dict[str, dict[str, Any]]]:
        reasons: list[str] = []
        rewards = models_spec.get(model_name, [])
        if not rewards:
            return False, [f"no planned rewards configured for {model_name}"], {}

        family_exact_builds_y = 0
        per_reward_y_stats: dict[str, dict[str, Any]] = {}

        for tgt in targets_required:
            if tgt not in norm_reports:
                reasons.append(f"missing target {tgt!r}")
                continue
            for reward in rewards:
                method_key = format_method_name(model_name, reward)
                alt_keys = (method_key,) if model_name != "exposure" else (method_key, "exposure")
                y_seed_summaries: list[dict[str, Any]] = []

                for seed in seeds_required:
                    # Check optional fit_records metadata (status + loadable checkpoint)
                    if fit_records is not None:
                        rec = fit_records.get((tgt, model_name, reward, seed))
                        if rec is None:
                            reasons.append(f"missing fit record for ({tgt}, {model_name}, {reward}, seed={seed})")
                        else:
                            if rec.get("status") not in (None, "complete", "completed", "ok"):
                                reasons.append(
                                    f"fit not complete for ({tgt}, {model_name}, {reward}, seed={seed}): status={rec.get('status')!r}"
                                )
                            if rec.get("checkpoint_loadable") is False or rec.get("reload_verified") is False:
                                reasons.append(
                                    f"unloadable checkpoint for ({tgt}, {model_name}, {reward}, seed={seed})"
                                )

                    seed_runs = norm_reports[tgt].get(seed)
                    if seed_runs is None:
                        reasons.append(f"missing eval report for ({tgt}, seed={seed})")
                        continue
                    episodes = None
                    for k in alt_keys:
                        if k in seed_runs:
                            episodes = seed_runs[k]
                            break
                    if episodes is None:
                        reasons.append(f"missing evaluated policy {method_key!r} for ({tgt}, seed={seed})")
                        continue

                    summary = summarize_episode_list(episodes)
                    if summary["policy_errors"] > 0:
                        reasons.append(
                            f"policy call errors ({summary['policy_errors']}) in {method_key} on ({tgt}, seed={seed})"
                        )
                    if summary["illegal_actions"] > 0:
                        reasons.append(
                            f"illegal actions ({summary['illegal_actions']}) in {method_key} on ({tgt}, seed={seed})"
                        )
                    if tgt == "y":
                        family_exact_builds_y += summary["exact_completions"]
                        y_seed_summaries.append(summary)

                if tgt == "y" and len(y_seed_summaries) == len(seeds_required):
                    per_reward_y_stats[reward] = {
                        "model": model_name,
                        "reward": reward,
                        "method": method_key,
                        "seeds": list(seeds_required),
                        "exact_completions_total_y": sum(s["exact_completions"] for s in y_seed_summaries),
                        "mean_completion_rate_y": float(np.mean([s["completion_rate"] for s in y_seed_summaries])),
                        "mean_damage_rate_y": _mean_or_none([s["damage_rate"] for s in y_seed_summaries]),
                        "mean_exposure_y": _mean_or_none([s["exposure_mean"] for s in y_seed_summaries]),
                        "mean_actions_y": _mean_or_none([s["actions_mean"] for s in y_seed_summaries]),
                        "mean_target_occupancy_pct_y": _mean_or_none([s["target_occupancy_pct"] for s in y_seed_summaries]),
                    }

        if family_exact_builds_y < 1:
            reasons.append(f"zero exact builds on target 'y' across all planned fits of {model_name}")

        return len(reasons) == 0, reasons, per_reward_y_stats

    disqualified_families: dict[str, list[str]] = {}
    surviving_custom_families: list[str] = []
    eligible_candidates: list[dict[str, Any]] = []

    for model_name in custom_models:
        if model_name not in models_spec:
            disqualified_families[model_name] = [f"model {model_name!r} absent from planned_models"]
            continue
        ok, reasons, reward_stats = _evaluate_family(model_name)
        if not ok:
            disqualified_families[model_name] = reasons
            continue
        surviving_custom_families.append(model_name)
        for reward, stats in reward_stats.items():
            if stats["exact_completions_total_y"] >= 1:
                eligible_candidates.append(stats)

    used_fallback = False
    fallback_disclosure: str | None = None

    if not eligible_candidates and fallback_model in models_spec:
        ok, reasons, reward_stats = _evaluate_family(fallback_model)
        if ok:
            used_fallback = True
            fallback_disclosure = (
                "No custom model family survived step-1 eligibility checks; falling back to "
                f"reference model {fallback_model!r} as documented in SWARM_PLAN.md."
            )
            for reward, stats in reward_stats.items():
                if stats["exact_completions_total_y"] >= 1:
                    eligible_candidates.append(stats)
        else:
            disqualified_families[fallback_model] = reasons

    def _rank_key(row: Mapping[str, Any]) -> tuple[float, float, float, float, str, str]:
        return (
            -_round_sort_key(row["mean_completion_rate_y"], default=-float("inf")),
            _round_sort_key(row["mean_damage_rate_y"], default=float("inf")),
            _round_sort_key(row["mean_exposure_y"], default=float("inf")),
            _round_sort_key(row["mean_actions_y"], default=float("inf")),
            str(row["model"]),
            str(row["reward"]),
        )

    ranked = sorted(eligible_candidates, key=_rank_key)
    for idx, row in enumerate(ranked, start=1):
        row["rank"] = idx

    if not ranked and not allow_empty:
        raise SelectionError(
            f"No eligible (model, reward) candidate survived selection. Disqualified families: {disqualified_families}"
        )

    selected = ranked[0] if ranked else None
    return {
        "selected": selected,
        "selected_model": selected["model"] if selected else None,
        "selected_reward": selected["reward"] if selected else None,
        "ranking": ranked,
        "surviving_custom_families": surviving_custom_families,
        "disqualified_families": disqualified_families,
        "used_fallback": used_fallback,
        "fallback_disclosure": fallback_disclosure,
        "pairing": {
            "evaluation_seed": pairing["evaluation_seed"],
            "episodes_per_target": pairing["episodes_per_target"],
            "distinct_starts": pairing["distinct_starts"],
            "declaration_sha256_by_target": pairing["declaration_sha256_by_target"],
        },
        "selection_rule": (
            "Rank eligible (model, reward) on target 'y' by mean exact completion rate across all training seeds; "
            "tie-break by lower damage rate -> lower exposure -> fewer actions -> (model, reward) alphabetically. "
            "Raw training return is never used."
        ),
    }


# ---------------------------------------------------------------------------
# Full comparison table builder (per-seed & aggregated across seeds)
# ---------------------------------------------------------------------------

def build_comparison_tables(
    reports_by_target: Mapping[str, Mapping[int | str, Mapping[str, Any]]],
    *,
    reference_method: str = "fixed_two",
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Verify pairing and compute per-seed and cross-seed summary tables with paired stats and 95% CIs."""
    pairing = verify_bundle_pairing(reports_by_target)

    per_seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for target_key, seed_map in reports_by_target.items():
        sorted_seeds = sorted((int(s) for s in seed_map.keys()))
        norm_by_seed = {int(s): normalize_report_runs(seed_map[s]) for s in sorted_seeds}

        # Collect ordered union of methods present on this target
        methods_order: list[str] = []
        for s in sorted_seeds:
            for m in norm_by_seed[s].keys():
                if m not in methods_order:
                    methods_order.append(m)

        has_ref = all(reference_method in norm_by_seed[s] for s in sorted_seeds)
        n_episodes = pairing["episodes_per_target"]

        # Draw ONE shared (n_resamples, n_episodes) index array for this target so all methods
        # and training seeds stay together at every sampled episode index.
        rng = np.random.default_rng(bootstrap_seed)
        shared_boot_indices = rng.integers(0, n_episodes, size=(int(bootstrap_resamples), n_episodes))

        for method in methods_order:
            model_name, reward_name = parse_method_name(method)
            is_control = model_name in CONTROL_METHODS
            seed_summaries: list[dict[str, Any]] = []
            seed_paired: list[dict[str, Any]] = []
            cand_eps_by_seed: list[list[dict[str, Any]]] = []
            ref_eps_by_seed: list[list[dict[str, Any]]] = []

            for seed in sorted_seeds:
                if method not in norm_by_seed[seed]:
                    continue
                episodes = norm_by_seed[seed][method]
                s_metrics = summarize_episode_list(episodes)
                seed_summaries.append(s_metrics)
                cand_eps_by_seed.append(episodes)

                p_stats: dict[str, Any] | None = None
                if has_ref:
                    ref_eps = norm_by_seed[seed][reference_method]
                    ref_eps_by_seed.append(ref_eps)
                    p_stats = paired_comparison_episodes(episodes, ref_eps)
                    seed_paired.append(p_stats)

                per_seed_rows.append(
                    {
                        "target": target_key,
                        "method": method,
                        "model": model_name,
                        "reward": reward_name,
                        "is_control": is_control,
                        "train_seed": seed,
                        "evaluation_seed": pairing["evaluation_seed"],
                        "declaration_sha256": pairing["declaration_sha256_by_target"][target_key],
                        "episodes": s_metrics["episodes"],
                        "valid_episodes": s_metrics["valid_episodes"],
                        "invalid_episodes": s_metrics["invalid_episodes"],
                        "invalid_reasons": json.dumps(s_metrics["invalid_reasons"], sort_keys=True),
                        "distinct_starts": s_metrics["distinct_starts"],
                        "exact_completions": s_metrics["exact_completions"],
                        "completion_rate": s_metrics["completion_rate"],
                        "damage_free_completions": s_metrics["damage_free_completions"],
                        "damage_free_completion_rate": s_metrics["damage_free_completion_rate"],
                        "damage_trials": s_metrics["damage_trials"],
                        "damage_rate": s_metrics["damage_rate"],
                        "target_occupancy_pct": s_metrics["target_occupancy_pct"],
                        "exposure_mean": s_metrics["exposure_mean"],
                        "actions_mean": s_metrics["actions_mean"],
                        "distance_per_action": s_metrics["distance_per_action"],
                        "distance_per_exposure": s_metrics["distance_per_exposure"],
                        "illegal_actions": s_metrics["illegal_actions"],
                        "policy_errors": s_metrics["policy_errors"],
                        "both_completed": p_stats["both_completed"] if p_stats else None,
                        "only_candidate_completed": p_stats["only_candidate_completed"] if p_stats else None,
                        "only_fixed_two_completed": p_stats["only_fixed_two_completed"] if p_stats else None,
                        "paired_action_diff": p_stats["mean_action_diff"] if p_stats else None,
                        "paired_exposure_diff": p_stats["mean_exposure_diff"] if p_stats else None,
                    }
                )

            if not seed_summaries:
                continue

            combined_invalid_reasons: Counter[str] = Counter()
            for s in seed_summaries:
                combined_invalid_reasons.update(s["invalid_reasons"])

            boot: dict[str, Any] | None = None
            if has_ref and len(cand_eps_by_seed) == len(ref_eps_by_seed) and cand_eps_by_seed:
                boot = paired_bootstrap_completion_ci(
                    cand_eps_by_seed,
                    ref_eps_by_seed,
                    n_resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                    resample_indices=shared_boot_indices,
                )

            comp_vals = [s["completion_rate"] for s in seed_summaries]
            df_comp_vals = [s["damage_free_completion_rate"] for s in seed_summaries]
            dmg_vals = [s["damage_rate"] for s in seed_summaries]
            occ_vals = [s["target_occupancy_pct"] for s in seed_summaries]
            exp_vals = [s["exposure_mean"] for s in seed_summaries]
            act_vals = [s["actions_mean"] for s in seed_summaries]

            summary_rows.append(
                {
                    "target": target_key,
                    "method": method,
                    "model": model_name,
                    "reward": reward_name,
                    "is_control": is_control,
                    "n_seeds": len(seed_summaries),
                    "episodes_per_seed": n_episodes,
                    "distinct_starts": pairing["distinct_starts"],
                    "valid_episodes_total": sum(s["valid_episodes"] for s in seed_summaries),
                    "invalid_episodes_total": sum(s["invalid_episodes"] for s in seed_summaries),
                    "invalid_reasons": json.dumps(dict(sorted(combined_invalid_reasons.items())), sort_keys=True),
                    "exact_completions_mean": float(np.mean([s["exact_completions"] for s in seed_summaries])),
                    "completion_rate": float(np.mean(comp_vals)),
                    "completion_rate_min": float(np.min(comp_vals)),
                    "completion_rate_max": float(np.max(comp_vals)),
                    "damage_free_completion_rate": float(np.mean(df_comp_vals)),
                    "damage_free_completion_rate_min": float(np.min(df_comp_vals)),
                    "damage_free_completion_rate_max": float(np.max(df_comp_vals)),
                    "damage_rate": _mean_or_none(dmg_vals),
                    "damage_rate_min": _min_or_none(dmg_vals),
                    "damage_rate_max": _max_or_none(dmg_vals),
                    "target_occupancy_pct": _mean_or_none(occ_vals),
                    "target_occupancy_pct_min": _min_or_none(occ_vals),
                    "target_occupancy_pct_max": _max_or_none(occ_vals),
                    "exposure_mean": _mean_or_none(exp_vals),
                    "exposure_min": _min_or_none(exp_vals),
                    "exposure_max": _max_or_none(exp_vals),
                    "actions_mean": _mean_or_none(act_vals),
                    "actions_min": _min_or_none(act_vals),
                    "actions_max": _max_or_none(act_vals),
                    "distance_per_action": _mean_or_none([s["distance_per_action"] for s in seed_summaries]),
                    "distance_per_exposure": _mean_or_none([s["distance_per_exposure"] for s in seed_summaries]),
                    "illegal_actions_total": sum(s["illegal_actions"] for s in seed_summaries),
                    "policy_errors_total": sum(s["policy_errors"] for s in seed_summaries),
                    "both_completed_mean": _mean_or_none([p["both_completed"] for p in seed_paired]) if seed_paired else None,
                    "both_completed_total": sum(p["both_completed"] for p in seed_paired) if seed_paired else None,
                    "only_candidate_completed_mean": _mean_or_none([p["only_candidate_completed"] for p in seed_paired]) if seed_paired else None,
                    "only_candidate_completed_total": sum(p["only_candidate_completed"] for p in seed_paired) if seed_paired else None,
                    "only_fixed_two_completed_mean": _mean_or_none([p["only_fixed_two_completed"] for p in seed_paired]) if seed_paired else None,
                    "only_fixed_two_completed_total": sum(p["only_fixed_two_completed"] for p in seed_paired) if seed_paired else None,
                    "paired_action_diff_mean": _mean_or_none([p["mean_action_diff"] for p in seed_paired]) if seed_paired else None,
                    "paired_exposure_diff_mean": _mean_or_none([p["mean_exposure_diff"] for p in seed_paired]) if seed_paired else None,
                    "completion_diff_vs_fixed_two": boot["point_estimate"] if boot else None,
                    "bootstrap_ci_low": boot["ci_low"] if boot else None,
                    "bootstrap_ci_high": boot["ci_high"] if boot else None,
                    "bootstrap_resamples": boot["n_resamples"] if boot else None,
                    "bootstrap_seed": boot["bootstrap_seed"] if boot else None,
                }
            )

    return {
        "pairing": {
            "evaluation_seed": pairing["evaluation_seed"],
            "episodes_per_target": pairing["episodes_per_target"],
            "distinct_starts": pairing["distinct_starts"],
            "declaration_sha256_by_target": pairing["declaration_sha256_by_target"],
            "train_seeds_by_target": pairing["train_seeds_by_target"],
        },
        "reference_method": reference_method,
        "summary_rows": summary_rows,
        "per_seed_rows": per_seed_rows,
    }


# ---------------------------------------------------------------------------
# Failure analysis & representative episode selection
# ---------------------------------------------------------------------------

def _extract_sensitive_steps(
    episode: Mapping[str, Any],
    sensitive_sites: Sequence[int],
) -> list[dict[str, Any]]:
    sens = set(int(s) for s in sensitive_sites)
    hits: list[dict[str, Any]] = []
    for step_idx, frame in enumerate(episode.get("frames", [])[1:], start=1):
        req_site = frame.get("requested_site")
        focus = frame.get("focus")
        if (req_site is not None and int(req_site) in sens) or (focus is not None and int(focus) in sens):
            hits.append(
                {
                    "step": step_idx,
                    "origin": frame.get("origin"),
                    "requested_site": req_site,
                    "focus": focus,
                    "landing": frame.get("landing"),
                    "requested_exposure": frame.get("requested_exposure"),
                    "event": frame.get("event"),
                }
            )
    return hits


def _episode_snapshot(episode: Mapping[str, Any], sensitive_sites: Sequence[int]) -> dict[str, Any]:
    m = episode["metrics"]
    return {
        "exact_completion": bool(m["exact_completion"]),
        "valid": bool(m["valid"]),
        "termination": m.get("termination"),
        "invalid_reason": m.get("invalid_reason"),
        "damage_events": int(m["damage_events"]),
        "actions": int(m["actions"]),
        "exposure": int(m["exposure"]),
        "accuracy_pct": float(m["accuracy_pct"]),
        "final": list(episode["final"]),
        "sensitive_steps": _extract_sensitive_steps(episode, sensitive_sites),
    }


def analyze_episodes(
    candidate_episodes: Sequence[Mapping[str, Any]],
    fixed_two_episodes: Sequence[Mapping[str, Any]],
    *,
    target_name: str = "y",
    sensitive_sites: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Identify representative success/failure episodes and site-11 sensitivity cases vs ``fixed_two``."""
    cand_pairs = extract_episode_pairs(candidate_episodes, label="candidate")
    ref_pairs = extract_episode_pairs(fixed_two_episodes, label="fixed_two")
    if cand_pairs != ref_pairs:
        raise PairingError("Candidate and fixed_two episodes are not paired for failure analysis")

    if sensitive_sites is None:
        sensitive_sites = (4, 11) if target_name == "y-risk" else (4,)
    sens_tuple = tuple(int(s) for s in sensitive_sites)

    records: list[dict[str, Any]] = []
    site_11_cases: list[dict[str, Any]] = []

    for idx, (c_ep, r_ep) in enumerate(zip(candidate_episodes, fixed_two_episodes)):
        c_snap = _episode_snapshot(c_ep, sens_tuple)
        r_snap = _episode_snapshot(r_ep, sens_tuple)
        c_done = c_snap["exact_completion"]
        r_done = r_snap["exact_completion"]
        if c_done and r_done:
            outcome = "both_completed"
        elif c_done and not r_done:
            outcome = "only_candidate_completed"
        elif not c_done and r_done:
            outcome = "only_fixed_two_completed"
        else:
            outcome = "neither_completed"

        rec = {
            "episode_index": idx,
            "episode_seed": int(c_ep["episode_seed"]),
            "initial": [int(s) for s in c_ep["initial"]],
            "outcome": outcome,
            "action_diff": c_snap["actions"] - r_snap["actions"],
            "exposure_diff": c_snap["exposure"] - r_snap["exposure"],
            "candidate": c_snap,
            "fixed_two": r_snap,
        }
        records.append(rec)

        # Highlight site-11 sensitivity interactions (especially relevant on y-risk)
        c_s11 = [st for st in c_snap["sensitive_steps"] if st["requested_site"] == 11 or st["focus"] == 11]
        r_s11 = [st for st in r_snap["sensitive_steps"] if st["requested_site"] == 11 or st["focus"] == 11]
        if c_s11 or r_s11:
            site_11_cases.append(
                {
                    "episode_index": idx,
                    "episode_seed": rec["episode_seed"],
                    "initial": rec["initial"],
                    "outcome": outcome,
                    "candidate_site11_steps": c_s11,
                    "fixed_two_site11_steps": r_s11,
                    "candidate_damage": c_snap["damage_events"],
                    "fixed_two_damage": r_snap["damage_events"],
                    "candidate_completed": c_done,
                    "fixed_two_completed": r_done,
                }
            )

    # Representative success:
    # 1) candidate succeeded damage-free in strictly fewer actions than fixed_two (both completed)
    # 2) candidate succeeded damage-free while fixed_two failed
    # 3) any damage-free candidate success (fewest actions)
    # 4) any candidate success
    successes = [r for r in records if r["candidate"]["exact_completion"]]
    rep_success = None
    if successes:
        def _success_priority(r: Mapping[str, Any]) -> tuple[int, int, int, int]:
            c = r["candidate"]
            df = 0 if c["damage_events"] == 0 else 1
            if r["outcome"] == "both_completed" and r["action_diff"] < 0:
                tier = 0
            elif r["outcome"] == "only_candidate_completed":
                tier = 1
            else:
                tier = 2
            return (df, tier, r["action_diff"], c["actions"])

        rep_success = min(successes, key=_success_priority)

    # Representative failure:
    # 1) candidate failed with synthetic_damage while fixed_two completed (preferring site-11 damage on y-risk)
    # 2) candidate failed with synthetic_damage
    # 3) candidate failed while fixed_two completed
    # 4) any candidate failure
    failures = [r for r in records if not r["candidate"]["exact_completion"]]
    rep_failure = None
    if failures:
        def _failure_priority(r: Mapping[str, Any]) -> tuple[int, int, int, int]:
            c = r["candidate"]
            has_s11_dmg = any(
                (st["requested_site"] == 11 or st["focus"] == 11) and st["event"] == "damage"
                for st in c["sensitive_steps"]
            )
            is_dmg = c["termination"] == "synthetic_damage" or c["damage_events"] > 0
            ref_won = r["outcome"] == "only_fixed_two_completed"
            return (
                0 if (ref_won and is_dmg and has_s11_dmg) else (
                    1 if (ref_won and is_dmg) else (
                        2 if is_dmg else (3 if ref_won else 4)
                    )
                ),
                0 if has_s11_dmg else 1,
                -c["damage_events"],
                r["episode_index"],
            )

        rep_failure = min(failures, key=_failure_priority)

    termination_counts = Counter(r["candidate"]["termination"] for r in records)
    return {
        "target": target_name,
        "sensitive_sites": list(sens_tuple),
        "total_episodes": len(records),
        "outcome_counts": dict(Counter(r["outcome"] for r in records)),
        "candidate_termination_counts": dict(sorted(termination_counts.items())),
        "representative_success": rep_success,
        "representative_failure": rep_failure,
        "site_11_sensitivity_cases": site_11_cases,
        "site_11_divergent_damage_cases": [
            c for c in site_11_cases if c["candidate_damage"] != c["fixed_two_damage"]
        ],
    }


# ---------------------------------------------------------------------------
# CSV and Markdown export helpers
# ---------------------------------------------------------------------------

def export_comparison_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """Write comparison table rows to a clean RFC-4180 CSV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        target.write_text("", encoding="utf-8")
        return target
    fieldnames = list(rows[0].keys())
    for row in rows[1:]:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return target


def _fmt_pct(value: float | None, decimals: int = 1) -> str:
    if value is None:
        return "—"
    return f"{100.0 * value:.{decimals}f}%"


def _fmt_num(value: float | None, decimals: int = 2, signed: bool = False) -> str:
    if value is None:
        return "—"
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{value:.{decimals}f}"


def _fmt_pct_range(mean: float | None, lo: float | None, hi: float | None) -> str:
    if mean is None:
        return "—"
    if lo is None or hi is None:
        return _fmt_pct(mean)
    return f"{100.0 * mean:.1f}% ({100.0 * lo:.1f}–{100.0 * hi:.1f}%)"


def _fmt_num_range(mean: float | None, lo: float | None, hi: float | None) -> str:
    if mean is None:
        return "—"
    if lo is None or hi is None:
        return _fmt_num(mean)
    return f"{mean:.2f} ({lo:.2f}–{hi:.2f})"


def format_comparison_markdown(
    summary_rows: Sequence[Mapping[str, Any]],
    per_seed_rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    selection: Mapping[str, Any] | None = None,
    pairing: Mapping[str, Any] | None = None,
    title: str = "Policy Comparison",
) -> str:
    """Render clean Markdown comparison tables grouped by target."""
    lines: list[str] = [f"# {title}", ""]

    if pairing:
        lines.append(
            f"- **Evaluation seed:** `{pairing.get('evaluation_seed')}` · "
            f"**Episodes/target:** {pairing.get('episodes_per_target')} · "
            f"**Distinct starts:** {pairing.get('distinct_starts')}"
        )
        shas = pairing.get("declaration_sha256_by_target", {})
        if shas:
            sha_parts = ", ".join(f"`{t}`: `{h[:12]}`" for t, h in shas.items())
            lines.append(f"- **Plan SHA-256 prefixes:** {sha_parts}")
        lines.append("")

    if selection:
        sel = selection.get("selected")
        lines.append("## Selection Result")
        lines.append("")
        if sel:
            lines.append(
                f"- **Selected policy:** `{sel['model']}/{sel['reward']}` "
                f"(mean exact completion on `y`: {_fmt_pct(sel['mean_completion_rate_y'])}, "
                f"damage: {_fmt_pct(sel['mean_damage_rate_y'])}, "
                f"exposure: {_fmt_num(sel['mean_exposure_y'])}, "
                f"actions: {_fmt_num(sel['mean_actions_y'])})"
            )
        else:
            lines.append("- **Selected policy:** None")
        if selection.get("used_fallback"):
            lines.append(f"- **Fallback disclosure:** {selection.get('fallback_disclosure')}")
        disq = selection.get("disqualified_families", {})
        if disq:
            lines.append("- **Disqualified families:**")
            for fam, reasons in disq.items():
                lines.append(f"  - `{fam}`: {'; '.join(reasons)}")
        lines.append("")

    targets: list[str] = []
    for r in summary_rows:
        t = str(r["target"])
        if t not in targets:
            targets.append(t)

    for target in targets:
        t_rows = [r for r in summary_rows if r["target"] == target]
        lines.append(f"## Target: `{target}`")
        lines.append("")
        lines.append(
            "| Method | Exact completion (min–max) | Damage rate (min–max) | Target occ. % | "
            "Exposure (min–max) | Actions (min–max) | Paired vs `fixed_two` (both / cand / ref) | "
            "ΔActions (both) | ΔExposure (both) | 95% Bootstrap CI (Δcomp) | Invalid trials |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in t_rows:
            comp = _fmt_pct_range(r["completion_rate"], r["completion_rate_min"], r["completion_rate_max"])
            dmg = _fmt_pct_range(r["damage_rate"], r["damage_rate_min"], r["damage_rate_max"])
            occ = _fmt_num(r["target_occupancy_pct"], 1) + "%" if r["target_occupancy_pct"] is not None else "—"
            exp = _fmt_num_range(r["exposure_mean"], r["exposure_min"], r["exposure_max"])
            act = _fmt_num_range(r["actions_mean"], r["actions_min"], r["actions_max"])
            if r["both_completed_mean"] is not None:
                paired_str = (
                    f"{r['both_completed_mean']:.1f} / "
                    f"{r['only_candidate_completed_mean']:.1f} / "
                    f"{r['only_fixed_two_completed_mean']:.1f}"
                )
            else:
                paired_str = "—"
            d_act = _fmt_num(r["paired_action_diff_mean"], 2, signed=True)
            d_exp = _fmt_num(r["paired_exposure_diff_mean"], 2, signed=True)
            if r["completion_diff_vs_fixed_two"] is not None:
                ci_str = (
                    f"{100.0 * r['completion_diff_vs_fixed_two']:+.1f} pp "
                    f"[{100.0 * r['bootstrap_ci_low']:+.1f}, {100.0 * r['bootstrap_ci_high']:+.1f}]"
                )
            else:
                ci_str = "—"
            inv_total = int(r["invalid_episodes_total"])
            inv_str = "0" if inv_total == 0 else f"{inv_total} ({r['invalid_reasons']})"
            lines.append(
                f"| `{r['method']}` | {comp} | {dmg} | {occ} | {exp} | {act} | "
                f"{paired_str} | {d_act} | {d_exp} | {ci_str} | {inv_str} |"
            )
        lines.append("")

    if per_seed_rows:
        lines.append("## Per-Seed Breakdown")
        lines.append("")
        lines.append(
            "| Target | Method | Seed | Exact builds | Completion | Damage rate | "
            "Target occ. % | Exposure | Actions | Both / Cand / Ref | ΔAct | ΔExp | Invalid |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in per_seed_rows:
            occ = _fmt_num(r["target_occupancy_pct"], 1) + "%" if r["target_occupancy_pct"] is not None else "—"
            paired = (
                f"{r['both_completed']}/{r['only_candidate_completed']}/{r['only_fixed_two_completed']}"
                if r["both_completed"] is not None
                else "—"
            )
            inv = "0" if int(r["invalid_episodes"]) == 0 else f"{r['invalid_episodes']} ({r['invalid_reasons']})"
            lines.append(
                f"| `{r['target']}` | `{r['method']}` | {r['train_seed']} | "
                f"{r['exact_completions']}/{r['episodes']} | {_fmt_pct(r['completion_rate'])} | "
                f"{_fmt_pct(r['damage_rate'])} | {occ} | {_fmt_num(r['exposure_mean'])} | "
                f"{_fmt_num(r['actions_mean'])} | {paired} | "
                f"{_fmt_num(r['paired_action_diff'], 2, signed=True)} | "
                f"{_fmt_num(r['paired_exposure_diff'], 2, signed=True)} | {inv} |"
            )
        lines.append("")

    return "\n".join(lines)


def export_comparison_markdown(markdown_text: str, path: str | Path) -> Path:
    """Write Markdown comparison tables to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(markdown_text, encoding="utf-8")
    return target


def export_all_comparison_artifacts(
    reports_by_target: Mapping[str, Mapping[int | str, Mapping[str, Any]]],
    output_dir: str | Path,
    *,
    selection: Mapping[str, Any] | None = None,
    reference_method: str = "fixed_two",
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    title: str = "Policy Comparison",
) -> dict[str, Any]:
    """Build and export summary CSV, per-seed CSV, Markdown table, and structured JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = build_comparison_tables(
        reports_by_target,
        reference_method=reference_method,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    summary_csv = export_comparison_csv(tables["summary_rows"], out / "comparison_summary.csv")
    per_seed_csv = export_comparison_csv(tables["per_seed_rows"], out / "comparison_per_seed.csv")
    md_text = format_comparison_markdown(
        tables["summary_rows"],
        tables["per_seed_rows"],
        selection=selection,
        pairing=tables["pairing"],
        title=title,
    )
    md_path = export_comparison_markdown(md_text, out / "comparison.md")
    json_payload = dict(tables)
    if selection is not None:
        json_payload["selection"] = selection
    json_path = write_json_atomic(out / "comparison.json", json_payload)
    return {
        "tables": tables,
        "summary_csv": str(summary_csv),
        "per_seed_csv": str(per_seed_csv),
        "markdown": str(md_path),
        "json": str(json_path),
    }
