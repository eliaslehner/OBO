"""Tabular Q-learning agent for beam dose selection over Greedy spatial moves."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from atomfab_gym import decode_action, encode_action, legal_actions, silicon_sites
from atomfab_gym.agents.reference import baseline

from y_lab.contract import assert_legal_action, fixed_two, write_json_atomic

FORMAT_VERSION = "y-lab-dose-q-v1"
DEFAULT_ALPHA = 0.2
DEFAULT_GAMMA = 0.95
DEFAULT_EPSILON = 0.25
SENSITIVITY_DAMAGE_THRESHOLD = 0.1
DOSE_LEVELS: tuple[int, int, int] = (1, 2, 3)

# Tie-breaking preference on exact Q-value ties: prefer fixed_two dose (2), then 1, then 3.
_TIE_BREAK_PRIORITY: dict[int, int] = {2: 3, 1: 2, 3: 1}

_GREEDY_CONTROLLER = baseline("greedy")


def classify_site_sensitivity(obs: Mapping[str, Any], focus_site: int, *, threshold: float = SENSITIVITY_DAMAGE_THRESHOLD) -> tuple[str, float]:
    """Classify focus-site sensitivity from public `obs['site_rates']`.

    Matches `ExposureAgent._choices` in `atomfab_gym.agents.reference`, which
    checks whether the dose-1 damage probability (`site_rates[focus, 0, 2]`)
    exceeds 0.1 (ordinary sites are ~0.008–0.01; sensitive sites are ~0.23).
    """
    damage_rate_dose1 = float(obs["site_rates"][focus_site, 0, 2])
    if not math.isfinite(damage_rate_dose1):
        raise ValueError(f"Nonfinite damage rate at site {focus_site}: {damage_rate_dose1!r}")
    label = "sensitive" if damage_rate_dose1 > threshold else "ordinary"
    return label, damage_rate_dose1


def bucket_unfilled_targets(unfilled_count: int) -> str:
    """Group unfilled target count into '0', '1', '2', or '>=3'."""
    if unfilled_count <= 0:
        return "0"
    if unfilled_count == 1:
        return "1"
    if unfilled_count == 2:
        return "2"
    return ">=3"


def bucket_remaining_actions(remaining_actions: int) -> str:
    """Group remaining action budget into '<=3' or '>3'."""
    return "<=3" if remaining_actions <= 3 else ">3"


def bucket_remaining_exposure(remaining_exposure: int) -> str:
    """Group remaining exposure budget into '<=6' or '>6'."""
    return "<=6" if remaining_exposure <= 6 else ">6"


def greedy_move_and_legal_doses(obs: Mapping[str, Any]) -> tuple[int, int, int, int, int, list[int]]:
    """Select `(slot, neighbor)` using `baseline('greedy')` and list legal doses.

    Returns `(greedy_action, slot, neighbor, origin_site, focus_site, legal_doses)`.
    Uses `silicon_sites(obs)` for persistent silicon slot order and filters
    doses in `{1, 2, 3}` against `legal_actions(obs)`.
    """
    greedy_action = int(_GREEDY_CONTROLLER(obs))
    slot, neighbor, _ = decode_action(greedy_action)
    sites = silicon_sites(obs)
    origin_site = int(sites[slot])
    focus_site = int(obs["neighbors"][origin_site, neighbor])

    legal_set = {int(a) for a in legal_actions(obs)}
    legal_doses = [dose for dose in DOSE_LEVELS if encode_action(slot, neighbor, dose) in legal_set]
    if not legal_doses:
        raise ValueError(f"Greedy move (slot={slot}, neighbor={neighbor}) has no legal doses")
    return greedy_action, int(slot), int(neighbor), origin_site, focus_site, legal_doses


def extract_state_features(
    obs: Mapping[str, Any],
    focus_site: int,
    *,
    sensitivity_threshold: float = SENSITIVITY_DAMAGE_THRESHOLD,
) -> dict[str, Any]:
    """Extract compact state features and canonical state key from public `obs`."""
    sensitivity, damage_rate_dose1 = classify_site_sensitivity(obs, focus_site, threshold=sensitivity_threshold)

    target_mask = np.asarray(obs["target_si"]).reshape(-1).astype(bool)
    si_mask = np.asarray(obs["si_at_site"], dtype=bool)
    unfilled_targets = int(np.sum(target_mask & ~si_mask))

    remaining_actions = int(obs["budget"][0])
    remaining_exposure = int(obs["budget"][1])

    unfilled_bucket = bucket_unfilled_targets(unfilled_targets)
    actions_bucket = bucket_remaining_actions(remaining_actions)
    exposure_bucket = bucket_remaining_exposure(remaining_exposure)

    state_key = (
        f"sens={sensitivity}"
        f"|unfilled={unfilled_bucket}"
        f"|act={actions_bucket}"
        f"|exp={exposure_bucket}"
    )
    return {
        "sensitivity": sensitivity,
        "focus_damage_rate_dose1": damage_rate_dose1,
        "unfilled_targets": unfilled_targets,
        "unfilled_bucket": unfilled_bucket,
        "remaining_actions": remaining_actions,
        "actions_bucket": actions_bucket,
        "remaining_exposure": remaining_exposure,
        "exposure_bucket": exposure_bucket,
        "state_key": state_key,
    }


def _select_best_dose(q_values: np.ndarray, legal_doses: list[int]) -> int:
    """Deterministically choose the highest-Q legal dose."""
    return int(
        max(
            legal_doses,
            key=lambda dose: (float(q_values[dose - 1]), _TIE_BREAK_PRIORITY[dose]),
        )
    )


class DoseQAgent:
    """Greedy-move, learned-dose tabular Q-learning agent.

    Greedy (`baseline("greedy")`) chooses the silicon slot and neighbor direction.
    A compact Q-table indexed by focus-site sensitivity, unfilled target bucket,
    remaining action bucket, and remaining exposure bucket selects the legal dose
    in `{1, 2, 3}`. Unseen states fall back to `y_lab.contract.fixed_two`.
    """

    def __init__(
        self,
        q_table: Mapping[str, np.ndarray | list[float]] | None = None,
        *,
        visits: Mapping[str, np.ndarray | list[int]] | None = None,
        alpha: float = DEFAULT_ALPHA,
        gamma: float = DEFAULT_GAMMA,
        epsilon: float = DEFAULT_EPSILON,
        sensitivity_threshold: float = SENSITIVITY_DAMAGE_THRESHOLD,
        training_steps: int = 0,
        training_episodes: int = 0,
        seed: int | None = None,
    ) -> None:
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.sensitivity_threshold = float(sensitivity_threshold)
        self.training_steps = int(training_steps)
        self.training_episodes = int(training_episodes)
        self.seed = None if seed is None else int(seed)

        self.q_table: dict[str, np.ndarray] = {}
        if q_table is not None:
            for key, values in q_table.items():
                arr = np.asarray(values, dtype=np.float64)
                if arr.shape != (3,) or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid Q-values for state {key!r}: {values!r}")
                self.q_table[str(key)] = arr.copy()

        self.visits: dict[str, np.ndarray] = {}
        if visits is not None:
            for key, counts in visits.items():
                arr = np.asarray(counts, dtype=np.int64)
                if arr.shape != (3,) or np.any(arr < 0):
                    raise ValueError(f"Invalid visit counts for state {key!r}: {counts!r}")
                self.visits[str(key)] = arr.copy()

        self._calls: int = 0
        self._fallbacks: int = 0

    def reset(self) -> None:
        """Episode-boundary hook required by evaluators.

        DoseQAgent is stateless across steps within an episode, so `reset()`
        preserves cumulative evaluation diagnostics (`calls`, `fallbacks`).
        """
        return None

    def reset_diagnostics(self) -> None:
        """Explicitly zero cumulative evaluation counters."""
        self._calls = 0
        self._fallbacks = 0

    def _decide(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        """Pure decision computation shared by `__call__` and `explain_decision`."""
        greedy_action, slot, neighbor, origin_site, focus_site, legal_doses = greedy_move_and_legal_doses(obs)
        features = extract_state_features(
            obs,
            focus_site,
            sensitivity_threshold=self.sensitivity_threshold,
        )
        state_key = features["state_key"]
        q_values = self.q_table.get(state_key)

        if q_values is None:
            fallback_used = True
            chosen_action = int(fixed_two(obs))
            fb_slot, fb_neighbor, chosen_dose = decode_action(chosen_action)
            if (fb_slot, fb_neighbor) != (slot, neighbor):
                raise RuntimeError(
                    f"fixed_two move {(fb_slot, fb_neighbor)} disagreed with greedy move {(slot, neighbor)}"
                )
            reason = (
                f"Unseen state '{state_key}'; fell back to fixed_two "
                f"(dose={chosen_dose}, remaining_exposure={features['remaining_exposure']})."
            )
            q_map = None
            visit_map = None
        else:
            fallback_used = False
            chosen_dose = _select_best_dose(q_values, legal_doses)
            chosen_action = assert_legal_action(obs, encode_action(slot, neighbor, chosen_dose))
            q_map = {int(dose): float(q_values[dose - 1]) for dose in legal_doses}
            visit_arr = self.visits.get(state_key)
            visit_map = (
                {int(dose): int(visit_arr[dose - 1]) for dose in legal_doses}
                if visit_arr is not None
                else None
            )
            q_summary = ", ".join(f"d{d}={q_map[d]:.3f}" for d in legal_doses)
            reason = (
                f"Seen state '{state_key}' on {features['sensitivity']} focus site {focus_site}; "
                f"selected legal dose {chosen_dose} with highest Q ({q_summary})."
            )

        return {
            "slot": slot,
            "origin_site": origin_site,
            "neighbor": neighbor,
            "focus_site": focus_site,
            "focus_damage_rate_dose1": features["focus_damage_rate_dose1"],
            "sensitivity": features["sensitivity"],
            "unfilled_targets": features["unfilled_targets"],
            "unfilled_bucket": features["unfilled_bucket"],
            "remaining_actions": features["remaining_actions"],
            "actions_bucket": features["actions_bucket"],
            "remaining_exposure": features["remaining_exposure"],
            "exposure_bucket": features["exposure_bucket"],
            "state_key": state_key,
            "legal_doses": legal_doses,
            "q_values": q_map,
            "visits": visit_map,
            "chosen_dose": int(chosen_dose),
            "chosen_action": int(chosen_action),
            "fallback_used": fallback_used,
            "greedy_action": greedy_action,
            "reason": reason,
        }

    def __call__(self, obs: Mapping[str, Any]) -> int:
        """Deterministically choose a legal beam action with learning disabled."""
        decision = self._decide(obs)
        self._calls += 1
        if decision["fallback_used"]:
            self._fallbacks += 1
        return int(decision["chosen_action"])

    def explain_decision(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        """Return a structured, side-effect-free explanation of the dose decision."""
        return self._decide(obs)

    def diagnostics(self) -> dict[str, Any]:
        """Return JSON-serializable diagnostics and hyperparameters."""
        return {
            "fallbacks": int(self._fallbacks),
            "calls": int(self._calls),
            "state_count": int(len(self.q_table)),
            "hyperparameters": {
                "alpha": float(self.alpha),
                "gamma": float(self.gamma),
                "epsilon": float(self.epsilon),
            },
            "sensitivity_threshold": float(self.sensitivity_threshold),
            "training_steps": int(self.training_steps),
            "training_episodes": int(self.training_episodes),
            "seed": self.seed,
        }

    def save(self, path: str | Path) -> Path:
        """Persist Q-table and metadata to a portable JSON checkpoint."""
        for key, arr in self.q_table.items():
            if arr.shape != (3,) or not np.isfinite(arr).all():
                raise ValueError(f"Refusing to save nonfinite Q-values for state {key!r}")
        payload = {
            "format": FORMAT_VERSION,
            "hyperparameters": {
                "alpha": float(self.alpha),
                "gamma": float(self.gamma),
                "epsilon": float(self.epsilon),
            },
            "sensitivity_threshold": float(self.sensitivity_threshold),
            "training_steps": int(self.training_steps),
            "training_episodes": int(self.training_episodes),
            "seed": self.seed,
            "q_table": {key: self.q_table[key].tolist() for key in sorted(self.q_table)},
            "visits": {key: self.visits[key].tolist() for key in sorted(self.visits)},
        }
        return write_json_atomic(path, payload)

    @classmethod
    def load(cls, path: str | Path) -> "DoseQAgent":
        """Load a `DoseQAgent` checkpoint from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT_VERSION:
            raise ValueError(
                f"Expected DoseQAgent checkpoint format {FORMAT_VERSION!r}, got {data.get('format')!r}"
            )
        hp = data["hyperparameters"]
        alpha = float(hp["alpha"])
        gamma = float(hp["gamma"])
        epsilon = float(hp["epsilon"])
        if not (math.isfinite(alpha) and math.isfinite(gamma) and math.isfinite(epsilon)):
            raise ValueError(f"Nonfinite hyperparameters in checkpoint: {hp!r}")
        return cls(
            q_table=data["q_table"],
            visits=data.get("visits"),
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            sensitivity_threshold=float(data.get("sensitivity_threshold", SENSITIVITY_DAMAGE_THRESHOLD)),
            training_steps=int(data.get("training_steps", 0)),
            training_episodes=int(data.get("training_episodes", 0)),
            seed=data.get("seed"),
        )


def train_agent(
    env: Any,
    seed: int,
    *,
    steps: int,
    alpha: float = DEFAULT_ALPHA,
    gamma: float = DEFAULT_GAMMA,
    epsilon: float = DEFAULT_EPSILON,
) -> DoseQAgent:
    """Train a `DoseQAgent` for exactly `steps` environment actions.

    Calls `env.reset(seed=seed)` once at the beginning, counts every `env.step`
    up to `steps`, resets immediately after `terminated or truncated`, and sets
    the bootstrapped future Q-value to `0.0` on any terminal or truncated step.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError(f"steps must be a positive int, got {steps!r}")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"seed must be a nonnegative int, got {seed!r}")
    if not (math.isfinite(alpha) and 0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
    if not (math.isfinite(gamma) and 0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma!r}")
    if not (math.isfinite(epsilon) and 0.0 <= epsilon <= 1.0):
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon!r}")

    agent = DoseQAgent(
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        training_steps=0,
        training_episodes=0,
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)

    episodes_completed = 0
    for _ in range(steps):
        _, slot, neighbor, _, focus_site, legal_doses = greedy_move_and_legal_doses(obs)
        features = extract_state_features(
            obs,
            focus_site,
            sensitivity_threshold=agent.sensitivity_threshold,
        )
        state_key = features["state_key"]

        if rng.random() < epsilon:
            chosen_dose = int(legal_doses[int(rng.integers(len(legal_doses)))])
            action = assert_legal_action(obs, encode_action(slot, neighbor, chosen_dose))
        else:
            q_values = agent.q_table.get(state_key)
            if q_values is None:
                action = int(fixed_two(obs))
                _, _, chosen_dose = decode_action(action)
            else:
                chosen_dose = _select_best_dose(q_values, legal_doses)
                action = assert_legal_action(obs, encode_action(slot, neighbor, chosen_dose))

        next_obs, reward, terminated, truncated, _ = env.step(action)
        reward_val = float(reward)
        if not math.isfinite(reward_val):
            raise ValueError(f"Nonfinite reward encountered during training: {reward!r}")

        if terminated or truncated:
            future_q = 0.0
        else:
            next_legal = legal_actions(next_obs)
            if len(next_legal) == 0:
                future_q = 0.0
            else:
                _, _, _, _, next_focus, next_legal_doses = greedy_move_and_legal_doses(next_obs)
                next_state_key = extract_state_features(
                    next_obs,
                    next_focus,
                    sensitivity_threshold=agent.sensitivity_threshold,
                )["state_key"]
                next_q = agent.q_table.get(next_state_key)
                if next_q is None:
                    future_q = 0.0
                else:
                    future_q = float(max(next_q[d - 1] for d in next_legal_doses))

        target = reward_val + gamma * future_q

        if state_key not in agent.q_table:
            agent.q_table[state_key] = np.zeros(3, dtype=np.float64)
            agent.visits[state_key] = np.zeros(3, dtype=np.int64)

        old_q = float(agent.q_table[state_key][chosen_dose - 1])
        new_q = old_q + alpha * (target - old_q)
        if not math.isfinite(new_q):
            raise ValueError(f"Nonfinite Q-value computed for state {state_key!r}, dose {chosen_dose}")
        agent.q_table[state_key][chosen_dose - 1] = new_q
        agent.visits[state_key][chosen_dose - 1] += 1
        agent.training_steps += 1

        if terminated or truncated:
            episodes_completed += 1
            obs, _ = env.reset()
        else:
            obs = next_obs

    agent.training_episodes = episodes_completed
    return agent


AGENT_CLASS = DoseQAgent

__all__ = [
    "AGENT_CLASS",
    "DEFAULT_ALPHA",
    "DEFAULT_EPSILON",
    "DEFAULT_GAMMA",
    "DOSE_LEVELS",
    "FORMAT_VERSION",
    "SENSITIVITY_DAMAGE_THRESHOLD",
    "DoseQAgent",
    "bucket_remaining_actions",
    "bucket_remaining_exposure",
    "bucket_unfilled_targets",
    "classify_site_sensitivity",
    "extract_state_features",
    "greedy_move_and_legal_doses",
    "train_agent",
]
