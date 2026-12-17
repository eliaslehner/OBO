"""Control policies, plan verification, final-seed lock, and single-plan bundle evaluation."""
from __future__ import annotations

from dataclasses import asdict
import json
import logging
from pathlib import Path
import secrets
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from atomfab_gym import decode_action, encode_action, legal_actions
from atomfab_gym.agents.reference import baseline
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate, export_report

from .contract import (
    EXPECTED_DEV_PLAN_PREFIXES,
    MODEL_REGISTRY,
    assert_legal_action,
    build_design,
    build_settings,
    collect_provenance,
    load_agent,
    load_config,
    sha256_file,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

# Required baselines passed to atomfab_gym.evaluation.policy.evaluate
BASELINES: tuple[str, ...] = ("random", "greedy", "dose_aware")
COMPARATOR_NAMES: tuple[str, ...] = ("fixed_two", "planner_two")

# Seeds reserved by pilot runs, training, shuffling, smoke tests, and dev evaluation.
# Final evaluation seed must be freshly generated and disjoint from all of these.
DEFAULT_FORBIDDEN_FINAL_SEEDS: frozenset[int] = frozenset(
    {
        17,        # pilot / starter training seed
        29,        # pilot training seed
        41,        # pilot training seed
        71,        # smoke test training seed
        72,        # smoke test evaluation seed
        101,       # swarm training seed
        211,       # swarm training seed
        307,       # swarm training seed
        9182,      # job shuffle seed
        845319,    # starter evaluation seed
        2601215,   # pilot evaluation seed
        3615101,   # swarm development evaluation seed
    }
)


class FinalTestLockedError(RuntimeError):
    """Raised when final evaluation is attempted without an unlocked frozen selection record."""


# ---------------------------------------------------------------------------
# Control comparators: fixed_two and planner_two
# ---------------------------------------------------------------------------

class FixedDoseController:
    """Select (slot, direction) via a reference baseline and cap dose at min(2, budget[1]).

    Implements the SWARM_PLAN.md comparator rules:
      - ``fixed_two``: uses ``baseline("greedy")`` for spatial move selection
      - ``planner_two``: uses ``baseline("planner")`` for spatial move selection
    Sets dose to ``min(2, int(obs["budget"][1]))``, re-encodes with ``encode_action``,
    and verifies legality against ``obs["action_mask"]`` and ``legal_actions(obs)``.
    """

    def __init__(self, base_name: str, *, name: str | None = None, dose_cap: int = 2) -> None:
        if base_name not in ("greedy", "planner"):
            raise ValueError(f"base_name must be 'greedy' or 'planner', got {base_name!r}")
        if type(dose_cap) is not int or not 1 <= dose_cap <= 3:
            raise ValueError(f"dose_cap must be an integer in 1..3, got {dose_cap!r}")
        self.base_name = base_name
        self.name = name or f"{base_name}_two"
        self.dose_cap = dose_cap
        # Both 'greedy' and 'planner' are deterministic and do not consume RNG draws.
        self._base_policy = baseline(base_name, seed=0)

    def reset(self) -> None:
        """Stateless controller; reset is a no-op."""

    def __call__(self, obs: Mapping[str, Any]) -> int:
        legal = legal_actions(obs)
        if len(legal) == 0:
            raise ValueError("No legal beam actions available")

        base_action = int(self._base_policy(obs))
        slot, direction, _ = decode_action(base_action)

        remaining_exposure = int(obs["budget"][1])
        if remaining_exposure < 1:
            raise ValueError(f"Non-positive remaining exposure budget: {remaining_exposure}")

        dose = min(self.dose_cap, remaining_exposure)
        action = int(encode_action(slot, direction, dose))

        mask = obs["action_mask"]
        if not (0 <= action < len(mask) and bool(mask[action])):
            # Defensive fallback for custom/adversarial masks: prefer a legal dose
            # for the same (slot, direction), otherwise use the guaranteed-legal base_action.
            chosen = None
            for alt_dose in (1, 2, 3):
                if alt_dose > remaining_exposure:
                    continue
                candidate = int(encode_action(slot, direction, alt_dose))
                if 0 <= candidate < len(mask) and bool(mask[candidate]):
                    chosen = candidate
                    break
            action = base_action if chosen is None else chosen

        return assert_legal_action(obs, action)

    def __repr__(self) -> str:
        return f"FixedDoseController(base_name={self.base_name!r}, name={self.name!r}, dose_cap={self.dose_cap})"


def make_fixed_two() -> FixedDoseController:
    """Create a fresh ``fixed_two`` comparator controller."""
    return FixedDoseController("greedy", name="fixed_two", dose_cap=2)


def make_planner_two() -> FixedDoseController:
    """Create a fresh ``planner_two`` comparator controller."""
    return FixedDoseController("planner", name="planner_two", dose_cap=2)


# Module-level callable singletons matching contract.py convenience exports
fixed_two = make_fixed_two()
planner_two = make_planner_two()


def control_comparators() -> dict[str, FixedDoseController]:
    """Return fresh instances of both required comparator policies."""
    return {
        "fixed_two": make_fixed_two(),
        "planner_two": make_planner_two(),
    }


# ---------------------------------------------------------------------------
# Dev plan hash verification
# ---------------------------------------------------------------------------

def verify_dev_plan_hash(
    target_key: str,
    plan: EvaluationPlan,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Verify and prominently log the dev EvaluationPlan SHA-256 prefix."""
    full_digest = plan.digest
    actual_prefix = full_digest[:12]
    expected_prefix = EXPECTED_DEV_PLAN_PREFIXES.get(target_key)
    matches = (actual_prefix == expected_prefix) if expected_prefix is not None else None

    result = {
        "target": target_key,
        "actual_prefix": actual_prefix,
        "expected_prefix": expected_prefix,
        "full_sha256": full_digest,
        "matches": matches,
        "numpy_version": np.__version__,
        "episodes": plan.episodes,
        "backend": plan.backend,
        "manual": plan.manual,
    }

    if matches is True:
        logger.info(
            "Dev EvaluationPlan hash verified for %s: %s (expected %s, NumPy %s)",
            target_key,
            actual_prefix,
            expected_prefix,
            np.__version__,
        )
    elif matches is False:
        msg = (
            f"Dev EvaluationPlan hash prefix mismatch for {target_key!r}: "
            f"got {actual_prefix!r}, expected {expected_prefix!r} (NumPy {np.__version__}, full={full_digest})"
        )
        logger.warning(msg)
        if strict:
            raise ValueError(msg)
    else:
        logger.info(
            "Dev EvaluationPlan hash for %s: %s (no expected prefix registered, NumPy %s)",
            target_key,
            actual_prefix,
            np.__version__,
        )
    return result


# ---------------------------------------------------------------------------
# Final evaluation seed lock
# ---------------------------------------------------------------------------

def _load_selection_record(selection_record: Mapping[str, Any] | Path | str | None) -> dict[str, Any]:
    if selection_record is None:
        raise FinalTestLockedError(
            "Final evaluation is locked: a frozen selection record with an unlocked final_seed is required."
        )
    if isinstance(selection_record, (str, Path)):
        path = Path(selection_record)
        if not path.is_file():
            raise FinalTestLockedError(f"Frozen selection record does not exist: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise FinalTestLockedError(f"Selection record at {path} must be a JSON object")
        return data
    if isinstance(selection_record, Mapping):
        return dict(selection_record)
    raise FinalTestLockedError(f"Unsupported selection_record type: {type(selection_record).__name__}")


def _extract_record_final_seed(record: Mapping[str, Any]) -> Any:
    if "final_seed" in record:
        return record["final_seed"]
    final_block = record.get("final")
    if isinstance(final_block, Mapping) and "seed" in final_block:
        return final_block["seed"]
    return None


def _extract_selected_pair(record: Mapping[str, Any]) -> tuple[str | None, str | None]:
    selected = record.get("selected")
    if isinstance(selected, Mapping):
        model = selected.get("model") or record.get("selected_model")
        reward = selected.get("reward") or record.get("selected_reward")
        return model, reward
    model = record.get("selected_model") or record.get("model")
    reward = record.get("selected_reward") or record.get("reward")
    return model, reward


def validate_final_seed(
    seed: Any = None,
    selection_record: Mapping[str, Any] | Path | str | None = None,
    *,
    forbidden_seeds: Iterable[int] = DEFAULT_FORBIDDEN_FINAL_SEEDS,
) -> int:
    """Validate that final evaluation is explicitly unlocked with a valid fresh integer seed.

    Raises ``FinalTestLockedError`` whenever:
      - ``selection_record`` is missing or not frozen
      - selected model / reward is missing from ``selection_record``
      - the final seed is ``None`` (locked) or not a nonnegative integer
      - an explicit ``seed`` argument is ``None`` or disagrees with ``selection_record``
      - the final seed collides with any pilot, training, shuffle, smoke, or dev seed
    """
    record = _load_selection_record(selection_record)

    # Check frozen flag / status
    frozen_flag = record.get("frozen")
    status = record.get("status")
    if frozen_flag is False or (frozen_flag is None and status not in ("frozen", "unlocked")):
        raise FinalTestLockedError(
            "Final evaluation is locked: selection record must have frozen=true (or status='frozen')."
        )

    sel_model, sel_reward = _extract_selected_pair(record)
    if not isinstance(sel_model, str) or not sel_model.strip():
        raise FinalTestLockedError("Selection record is missing a valid selected model.")
    if not isinstance(sel_reward, str) or not sel_reward.strip():
        raise FinalTestLockedError("Selection record is missing a valid selected reward.")

    record_seed = _extract_record_final_seed(record)
    if record_seed is None:
        raise FinalTestLockedError(
            "Final evaluation is locked: selection record final_seed is null."
        )
    if isinstance(record_seed, bool) or not isinstance(record_seed, int) or record_seed < 0:
        raise FinalTestLockedError(
            f"Selection record final_seed must be a nonnegative integer, got {record_seed!r}"
        )

    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise FinalTestLockedError(f"Final evaluation seed must be a nonnegative integer, got {seed!r}")
        if seed != record_seed:
            raise FinalTestLockedError(
                f"Requested final seed {seed} does not match unlocked selection record final_seed {record_seed}."
            )

    forbidden = set(int(s) for s in forbidden_seeds)
    extra_excluded = record.get("excluded_seeds")
    if isinstance(extra_excluded, Iterable) and not isinstance(extra_excluded, (str, bytes)):
        for item in extra_excluded:
            if isinstance(item, int) and not isinstance(item, bool):
                forbidden.add(item)

    if record_seed in forbidden:
        raise FinalTestLockedError(
            f"Final evaluation seed {record_seed} collides with a reserved pilot/training/smoke/dev seed."
        )
    return int(record_seed)


def generate_fresh_final_seed(
    *,
    forbidden_seeds: Iterable[int] = DEFAULT_FORBIDDEN_FINAL_SEEDS,
) -> int:
    """Generate a fresh positive integer seed disjoint from all reserved seeds."""
    forbidden = {int(s) for s in forbidden_seeds}
    while True:
        candidate = secrets.randbelow(2**31 - 1) + 1
        if candidate not in forbidden:
            return int(candidate)


# ---------------------------------------------------------------------------
# Single-plan target+seed bundle evaluation
# ---------------------------------------------------------------------------

def _verify_internal_report_pairing(report: Mapping[str, Any]) -> None:
    """Verify every controller in a single report shares identical ordered (episode_seed, initial) pairs."""
    runs = report.get("runs")
    if not isinstance(runs, Mapping) or not runs:
        raise ValueError("Evaluation report contains no runs")
    iterator = iter(runs.items())
    ref_name, ref_episodes = next(iterator)
    ref_pairs = [(int(ep["episode_seed"]), tuple(int(s) for s in ep["initial"])) for ep in ref_episodes]
    for name, episodes in iterator:
        pairs = [(int(ep["episode_seed"]), tuple(int(s) for s in ep["initial"])) for ep in episodes]
        if pairs != ref_pairs:
            raise RuntimeError(
                f"Internal pairing mismatch between {ref_name!r} and {name!r} inside single evaluate() call"
            )


def load_candidate_policies_from_manifest(
    manifest: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Callable[[Mapping[str, Any]], int]], dict[str, dict[str, Any]]]:
    """Load candidate checkpoints from a mapping of ``method_name -> {model, checkpoint, ...}``.

    Returns ``(policies_by_name, checkpoint_metadata)``.
    """
    policies: dict[str, Callable[[Mapping[str, Any]], int]] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for method_name, entry in manifest.items():
        model_name = str(entry["model"])
        ckpt_path = Path(entry["checkpoint"])
        if model_name not in MODEL_REGISTRY:
            raise KeyError(f"Unknown model {model_name!r} for candidate {method_name!r}")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint for {method_name!r}: {ckpt_path}")
        actual_sha = sha256_file(ckpt_path)
        expected_sha = entry.get("checkpoint_sha256")
        if expected_sha is not None and actual_sha != expected_sha:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {method_name!r}: expected {expected_sha}, got {actual_sha}"
            )
        policies[method_name] = load_agent(model_name, ckpt_path)
        metadata[method_name] = {
            "model": model_name,
            "reward": entry.get("reward"),
            "seed": entry.get("seed"),
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": actual_sha,
        }
    return policies, metadata


def evaluate_target_seed_bundle(
    target_key: str,
    candidate_policies: Mapping[str, Callable[[Mapping[str, Any]], int]],
    *,
    phase: str = "dev",
    train_seed: int | None = None,
    eval_seed: int | None = None,
    episodes: int | None = None,
    primary_name: str | None = None,
    include_controls: bool = True,
    baselines: Sequence[str] | None = None,
    selection_record: Mapping[str, Any] | Path | str | None = None,
    cfg: dict[str, Any] | None = None,
    training_metadata: Mapping[str, Any] | None = None,
    agent_description: str | None = None,
    output_dir: Path | str | None = None,
    export_html: bool = True,
    strict_dev_hash: bool = False,
    backend: str | None = None,
) -> dict[str, Any]:
    """Evaluate all candidates and controls for a (target, train_seed) in ONE ``evaluate()`` call.

    Uses ONE ``EvaluationPlan(..., backend="hybrid", manual=False)`` and ONE declared seed so
    every candidate, ``exposure``, ``fixed_two``, ``planner_two``, and the 3 baselines share the
    exact same ordered starts and per-decision random streams.

    The returned report preserves native ``atomfab_gym`` compatibility (keeping ``"policy"`` as
    the primary key in ``runs``/``summaries``) while recording ``primary_policy_name`` and
    ``policy_aliases`` so ``compare.py`` maps every method unambiguously.
    """
    cfg = cfg if cfg is not None else load_config()
    if phase not in ("dev", "final", "smoke", "custom"):
        raise ValueError(f"phase must be one of ('dev', 'final', 'smoke', 'custom'), got {phase!r}")

    resolved_backend = str(cfg["backend"] if backend is None else backend)
    if phase in ("dev", "final") and resolved_backend != "hybrid":
        raise ValueError(f"Phase {phase!r} requires backend='hybrid', got {resolved_backend!r}")

    # Resolve episode count & seed, enforcing final-test lock strictly
    if phase == "dev":
        resolved_episodes = int(cfg["dev"]["episodes"] if episodes is None else episodes)
        resolved_seed = int(cfg["dev"]["seed"] if eval_seed is None else eval_seed)
    elif phase == "final":
        resolved_episodes = int(cfg["final"]["episodes"] if episodes is None else episodes)
        # Final test cannot run if seed is null or selection record is missing/unlocked
        if eval_seed is None and selection_record is None:
            raise FinalTestLockedError(
                "Final evaluation is locked: final.seed is null and no frozen selection record was supplied."
            )
        forbidden = set(DEFAULT_FORBIDDEN_FINAL_SEEDS)
        forbidden.update(int(s) for s in cfg["train"]["seeds"])
        forbidden.add(int(cfg["train"]["shuffle_seed"]))
        if cfg["dev"].get("seed") is not None:
            forbidden.add(int(cfg["dev"]["seed"]))
        resolved_seed = validate_final_seed(
            eval_seed,
            selection_record=selection_record,
            forbidden_seeds=forbidden,
        )
    elif phase == "smoke":
        resolved_episodes = int(4 if episodes is None else episodes)
        resolved_seed = int(72 if eval_seed is None else eval_seed)
    else:
        if episodes is None or eval_seed is None:
            raise ValueError("phase='custom' requires explicit episodes and eval_seed")
        resolved_episodes = int(episodes)
        resolved_seed = int(eval_seed)

    if isinstance(resolved_seed, bool) or not isinstance(resolved_seed, int) or resolved_seed < 0:
        raise ValueError(f"Evaluation seed must be a nonnegative integer, got {resolved_seed!r}")

    design = build_design(target_key, cfg)
    settings = build_settings(cfg)
    plan = EvaluationPlan(
        structure=design,
        settings=settings,
        episodes=resolved_episodes,
        manual=False,
        backend=resolved_backend,
    )

    dev_hash_check: dict[str, Any] | None = None
    if phase == "dev" and resolved_episodes == int(cfg["dev"]["episodes"]):
        dev_hash_check = verify_dev_plan_hash(target_key, plan, strict=strict_dev_hash)

    # Assemble primary policy, comparators, and baselines for ONE evaluate() call
    resolved_baselines: tuple[str, ...] = (
        tuple(baselines)
        if baselines is not None
        else (tuple(cfg.get("baselines", BASELINES)) if include_controls else ())
    )

    policy_map: dict[str, Callable[[Mapping[str, Any]], int]] = dict(candidate_policies)
    if include_controls:
        for ctrl_name, ctrl_policy in control_comparators().items():
            policy_map.setdefault(ctrl_name, ctrl_policy)

    if not policy_map:
        raise ValueError("No policies supplied for evaluation")

    if primary_name is None:
        resolved_primary = next(iter(policy_map.keys()))
    else:
        if primary_name not in policy_map:
            raise KeyError(f"primary_name {primary_name!r} not found in policies {list(policy_map)}")
        resolved_primary = primary_name

    primary_policy = policy_map[resolved_primary]
    comparators: dict[str, Callable[[Mapping[str, Any]], int]] = {}
    for name, fn in policy_map.items():
        if name == resolved_primary:
            continue
        if name in resolved_baselines or name == "policy":
            raise ValueError(f"Comparator name {name!r} collides with baseline or reserved 'policy' key")
        comparators[name] = fn

    training_payload: dict[str, Any] = {
        "phase": phase,
        "target": target_key,
        "train_seed": train_seed,
        "backend": resolved_backend,
        "manual": False,
        "primary_policy_name": resolved_primary,
        "evaluated_methods": [resolved_primary, *comparators.keys(), *resolved_baselines],
        "settings": asdict(settings),
        "provenance": collect_provenance(),
    }
    if dev_hash_check is not None:
        training_payload["dev_plan_hash_check"] = dev_hash_check
    if training_metadata:
        training_payload.update(dict(training_metadata))

    desc = agent_description or f"{resolved_primary} ({phase}, target={target_key}, train_seed={train_seed})"
    report = evaluate(
        plan,
        primary_policy,
        seed=resolved_seed,
        baselines=resolved_baselines,
        comparators=comparators,
        agent_description=desc,
        training=training_payload,
    )

    # Record canonical method alias without breaking native report_html/verify expectations
    report["phase"] = phase
    report["target"] = target_key
    report["train_seed"] = train_seed
    report["primary_policy_name"] = resolved_primary
    report["policy_aliases"] = {"policy": resolved_primary}
    if dev_hash_check is not None:
        report["dev_plan_hash_check"] = dev_hash_check

    _verify_internal_report_pairing(report)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        plan.save(out / "evaluation-plan.json")
        if export_html:
            export_report(report, out)
        else:
            write_json_atomic(out / "report.json", report)
        compact_summary = {
            "phase": phase,
            "target": target_key,
            "train_seed": train_seed,
            "evaluation_seed": report["evaluation_seed"],
            "declaration_sha256": report["declaration_sha256"],
            "primary_policy_name": resolved_primary,
            "policy_aliases": report["policy_aliases"],
            "dev_plan_hash_check": dev_hash_check,
            "summaries": report["summaries"],
            "comparisons": report["comparisons"],
        }
        write_json_atomic(out / "summary.json", compact_summary)

    return report
