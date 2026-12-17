"""Route-selection tabular Q-learning agent (`route_q`) for AtomFab Challenge 3.18.

At each step, this agent computes the move `(slot, neighbor)` proposed by
`baseline("greedy")` and the move proposed by `baseline("planner")`, applying
the exact `fixed_two` dose rule `min(2, int(obs["budget"][1]))` to both.

When Greedy and Planner propose the identical command, the state has a single
action (`len(q[state]) == 1`) so there is no spurious two-action split. When
their proposals differ, a compact Q-table chooses between `{0: "greedy",
1: "planner"}`. For unseen states during evaluation, the policy deterministically
falls back to `fixed_two` and increments the fallback counter.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from atomfab_gym import decode_action, silicon_sites
from y_lab.contract import assert_legal_action, fixed_two, planner_two, write_json_atomic

CHECKPOINT_FORMAT = "y-lab-route-q-v1"
SENSITIVE_DAMAGE_THRESHOLD = 0.1

DEFAULT_ALPHA = 0.2
DEFAULT_GAMMA = 0.95
DEFAULT_EPSILON = 0.25

ROUTE_GREEDY = 0
ROUTE_PLANNER = 1
ROUTE_NAMES: tuple[str, str] = ("greedy", "planner")


def _bin_unfilled_targets(unfilled: int) -> str:
    if unfilled <= 1:
        return "1"
    if unfilled == 2:
        return "2"
    return ">=3"


def _bin_remaining_actions(remaining_actions: int) -> str:
    return "<=3" if remaining_actions <= 3 else ">3"


def _bin_remaining_exposure(remaining_exposure: int) -> str:
    return "<=6" if remaining_exposure <= 6 else ">6"


def _is_sensitive_site(obs: Mapping[str, Any], site: int) -> bool:
    """Detect sensitive sites purely from public `obs['site_rates']`."""
    return bool(float(obs["site_rates"][site, 0, 2]) > SENSITIVE_DAMAGE_THRESHOLD)


def _extract_proposal_details(obs: Mapping[str, Any], action: int) -> dict[str, Any]:
    """Decode a beam command using persistent `silicon_sites(obs)` ordering."""
    si_sites = silicon_sites(obs)
    slot, neighbor, dose = decode_action(action)
    origin_site = int(si_sites[slot])
    focus_site = int(obs["neighbors"][origin_site, neighbor])
    focus_sensitive = _is_sensitive_site(obs, focus_site)
    focus_is_target = bool(obs["target_si"][0, focus_site])
    rates = obs["site_rates"][focus_site, dose - 1]
    return {
        "action": int(action),
        "slot": int(slot),
        "neighbor": int(neighbor),
        "dose": int(dose),
        "origin_site": origin_site,
        "focus_site": focus_site,
        "focus_sensitive": focus_sensitive,
        "focus_is_target": focus_is_target,
        "focus_exchange_prob": float(rates[0]),
        "focus_unintended_prob": float(rates[1]),
        "focus_damage_prob": float(rates[2]),
        "focus_miss_prob": float(rates[3]),
    }


def extract_route_state(obs: Mapping[str, Any]) -> dict[str, Any]:
    """Build the compact discrete routing state and legal candidate actions from public `obs`.

    Never steps any simulator; uses only public observation arrays and persistent
    `silicon_sites(obs)` slot order.
    """
    greedy_action = fixed_two(obs)
    planner_action = planner_two(obs)

    greedy_info = _extract_proposal_details(obs, greedy_action)
    planner_info = _extract_proposal_details(obs, planner_action)

    proposals_identical = greedy_action == planner_action
    agree_flag = 1 if proposals_identical else 0

    target_mask = np.asarray(obs["target_si"][0], dtype=bool)
    si_mask = np.asarray(obs["si_at_site"], dtype=bool)
    unfilled_targets = int(np.sum(target_mask & ~si_mask))
    remaining_actions = int(obs["budget"][0])
    remaining_exposure = int(obs["budget"][1])

    unfilled_bin = _bin_unfilled_targets(unfilled_targets)
    actions_bin = _bin_remaining_actions(remaining_actions)
    exposure_bin = _bin_remaining_exposure(remaining_exposure)

    g_sens = int(greedy_info["focus_sensitive"])
    g_tgt = int(greedy_info["focus_is_target"])
    p_sens = int(planner_info["focus_sensitive"])
    p_tgt = int(planner_info["focus_is_target"])

    state_key = (
        f"agree={agree_flag}"
        f"|g=({g_sens},{g_tgt})"
        f"|p=({p_sens},{p_tgt})"
        f"|unfilled={unfilled_bin}"
        f"|act={actions_bin}"
        f"|exp={exposure_bin}"
    )

    candidates: tuple[int, ...] = (
        (greedy_action,) if proposals_identical else (greedy_action, planner_action)
    )

    return {
        "state_key": state_key,
        "proposals_identical": proposals_identical,
        "candidates": candidates,
        "greedy": greedy_info,
        "planner": planner_info,
        "features": {
            "proposals_agree": proposals_identical,
            "greedy_focus_sensitive": bool(g_sens),
            "greedy_focus_is_target": bool(g_tgt),
            "planner_focus_sensitive": bool(p_sens),
            "planner_focus_is_target": bool(p_tgt),
            "unfilled_targets": unfilled_targets,
            "unfilled_targets_bin": unfilled_bin,
            "remaining_actions": remaining_actions,
            "remaining_actions_bin": actions_bin,
            "remaining_exposure": remaining_exposure,
            "remaining_exposure_bin": exposure_bin,
        },
    }


def _expected_action_count(state_key: str) -> int:
    if state_key.startswith("agree=1|"):
        return 1
    if state_key.startswith("agree=0|"):
        return 2
    raise ValueError(f"Malformed RouteQAgent state key: {state_key!r}")


class RouteQAgent:
    """Tabular Q-learning router between `fixed_two` (Greedy) and `planner_two` (Planner)."""

    def __init__(
        self,
        q: Mapping[str, np.ndarray | list[float]] | None = None,
        *,
        alpha: float = DEFAULT_ALPHA,
        gamma: float = DEFAULT_GAMMA,
        epsilon: float = DEFAULT_EPSILON,
        training_steps: int = 0,
        training_episodes: int = 0,
    ) -> None:
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        for name, val in (("alpha", self.alpha), ("gamma", self.gamma), ("epsilon", self.epsilon)):
            if not math.isfinite(val):
                raise ValueError(f"Hyperparameter {name} must be finite, got {val!r}")
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma!r}")
        if not (0.0 <= self.epsilon <= 1.0):
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

        self.training_steps = int(training_steps)
        self.training_episodes = int(training_episodes)

        self.q: dict[str, np.ndarray] = {}
        if q is not None:
            for key, raw_vals in q.items():
                if not isinstance(key, str):
                    raise TypeError(f"Q-table keys must be str, got {type(key).__name__}")
                arr = np.asarray(raw_vals, dtype=np.float64).copy()
                expected_len = _expected_action_count(key)
                if arr.ndim != 1 or arr.shape[0] != expected_len:
                    raise ValueError(
                        f"State {key!r} requires {expected_len} Q-value(s), got shape {arr.shape}"
                    )
                if not np.isfinite(arr).all():
                    raise ValueError(f"Non-finite Q-values for state {key!r}: {arr.tolist()}")
                self.q[key] = arr

        # Cumulative evaluation diagnostics (preserved across episode reset() calls)
        self._episodes = 0
        self._calls = 0
        self._disagreement_steps = 0
        self._planner_choices = 0
        self._greedy_choices = 0
        self._identical_proposal_steps = 0
        self._fallbacks = 0

    def reset(self) -> None:
        """Per-episode reset hook invoked by evaluators.

        RouteQAgent is memoryless across steps; episode resets do not erase
        cumulative evaluation diagnostics so callers can inspect totals after
        multi-episode evaluation. Use `reset_diagnostics()` to zero counters.
        """
        self._episodes += 1

    def reset_diagnostics(self) -> None:
        """Explicitly zero all evaluation diagnostic counters."""
        self._episodes = 0
        self._calls = 0
        self._disagreement_steps = 0
        self._planner_choices = 0
        self._greedy_choices = 0
        self._identical_proposal_steps = 0
        self._fallbacks = 0

    def _decide(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        """Pure deterministic decision computation (no side effects)."""
        extracted = extract_route_state(obs)
        state_key = extracted["state_key"]
        proposals_identical = extracted["proposals_identical"]
        candidates = extracted["candidates"]

        q_vals = self.q.get(state_key)
        seen = q_vals is not None

        if proposals_identical:
            chosen_idx = 0
            chosen_action = candidates[0]
            if seen:
                q_map: dict[str, float] | None = {"agreed": float(q_vals[0])}
                chosen_route = "agreed"
            else:
                q_map = None
                chosen_route = "fallback_fixed_two"
        else:
            if seen:
                q_greedy = float(q_vals[ROUTE_GREEDY])
                q_planner = float(q_vals[ROUTE_PLANNER])
                q_map = {"greedy": q_greedy, "planner": q_planner}
                # Deterministic tie-breaking: prefer greedy (fixed_two) on ties.
                if q_planner > q_greedy:
                    chosen_idx = ROUTE_PLANNER
                    chosen_route = "planner"
                else:
                    chosen_idx = ROUTE_GREEDY
                    chosen_route = "greedy"
                chosen_action = candidates[chosen_idx]
            else:
                q_map = None
                chosen_idx = ROUTE_GREEDY
                chosen_route = "fallback_fixed_two"
                chosen_action = candidates[ROUTE_GREEDY]

        chosen_action = assert_legal_action(obs, chosen_action)
        return {
            "extracted": extracted,
            "state_seen": seen,
            "used_fallback": not seen,
            "q_values": q_map,
            "chosen_index": chosen_idx,
            "chosen_route": chosen_route,
            "chosen_action": chosen_action,
        }

    def __call__(self, obs: Mapping[str, Any]) -> int:
        """Deterministically choose a legal beam action (exploration/learning disabled)."""
        decision = self._decide(obs)
        proposals_identical = decision["extracted"]["proposals_identical"]

        self._calls += 1
        if decision["used_fallback"]:
            self._fallbacks += 1

        if proposals_identical:
            self._identical_proposal_steps += 1
        else:
            self._disagreement_steps += 1
            if decision["chosen_route"] == "planner":
                self._planner_choices += 1
            else:
                self._greedy_choices += 1

        return int(decision["chosen_action"])

    def diagnostics(self) -> dict[str, Any]:
        """Return JSON-serializable routing, fallback, table, and hyperparameter stats."""
        agree_states = sum(1 for arr in self.q.values() if arr.shape[0] == 1)
        disagree_states = sum(1 for arr in self.q.values() if arr.shape[0] == 2)
        return {
            "calls": int(self._calls),
            "episodes": int(self._episodes),
            "disagreement_steps": int(self._disagreement_steps),
            "planner_choices": int(self._planner_choices),
            "greedy_choices": int(self._greedy_choices),
            "identical_proposal_steps": int(self._identical_proposal_steps),
            "fallbacks": int(self._fallbacks),
            "disagreement_rate": (
                float(self._disagreement_steps / self._calls) if self._calls > 0 else None
            ),
            "planner_choice_rate": (
                float(self._planner_choices / self._disagreement_steps)
                if self._disagreement_steps > 0
                else None
            ),
            "fallback_rate": (
                float(self._fallbacks / self._calls) if self._calls > 0 else None
            ),
            "state_count": int(len(self.q)),
            "agree_state_count": int(agree_states),
            "disagree_state_count": int(disagree_states),
            "training_steps": int(self.training_steps),
            "training_episodes": int(self.training_episodes),
            "hyperparameters": {
                "alpha": float(self.alpha),
                "gamma": float(self.gamma),
                "epsilon": float(self.epsilon),
            },
        }

    def explain_decision(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        """Explain a concrete routing decision without mutating diagnostic counters."""
        decision = self._decide(obs)
        extracted = decision["extracted"]
        g = extracted["greedy"]
        p = extracted["planner"]
        feats = extracted["features"]
        q_vals = decision["q_values"]
        chosen_route = decision["chosen_route"]

        if extracted["proposals_identical"]:
            if decision["state_seen"]:
                summary = (
                    f"Greedy and Planner agree on slot {g['slot']} (site {g['origin_site']} -> "
                    f"focus {g['focus_site']}, sensitive={g['focus_sensitive']}, "
                    f"target={g['focus_is_target']}, dose={g['dose']}); "
                    f"single-action Q={q_vals['agreed']:.3f}."
                )
            else:
                summary = (
                    f"Greedy and Planner agree on slot {g['slot']} (site {g['origin_site']} -> "
                    f"focus {g['focus_site']}, dose={g['dose']}); unseen state, "
                    f"falling back to fixed_two."
                )
        else:
            if decision["state_seen"]:
                summary = (
                    f"Disagreement: Greedy proposes slot {g['slot']}->{g['focus_site']} "
                    f"(sens={g['focus_sensitive']}, tgt={g['focus_is_target']}, Q={q_vals['greedy']:.3f}) "
                    f"vs Planner slot {p['slot']}->{p['focus_site']} "
                    f"(sens={p['focus_sensitive']}, tgt={p['focus_is_target']}, Q={q_vals['planner']:.3f}) "
                    f"at dose={g['dose']} (unfilled={feats['unfilled_targets']}, "
                    f"act={feats['remaining_actions']}, exp={feats['remaining_exposure']}); "
                    f"chose {chosen_route} (action={decision['chosen_action']})."
                )
            else:
                summary = (
                    f"Disagreement on unseen state: Greedy proposes slot {g['slot']}->{g['focus_site']} "
                    f"(sens={g['focus_sensitive']}, tgt={g['focus_is_target']}) vs Planner "
                    f"slot {p['slot']}->{p['focus_site']} "
                    f"(sens={p['focus_sensitive']}, tgt={p['focus_is_target']}); "
                    f"falling back to fixed_two (action={decision['chosen_action']})."
                )

        return {
            "state_key": extracted["state_key"],
            "state_seen": bool(decision["state_seen"]),
            "used_fallback": bool(decision["used_fallback"]),
            "proposals_identical": bool(extracted["proposals_identical"]),
            "state_features": feats,
            "greedy_proposal": g,
            "planner_proposal": p,
            "q_values": q_vals,
            "chosen_route": chosen_route,
            "chosen_action": int(decision["chosen_action"]),
            "summary": summary,
        }

    def save(self, path: str | Path) -> Path:
        """Serialize Q-table and hyperparameters atomically to portable JSON."""
        q_payload: dict[str, list[float]] = {}
        for key in sorted(self.q):
            arr = self.q[key]
            if not np.isfinite(arr).all():
                raise ValueError(f"Cannot save non-finite Q-values for state {key!r}")
            q_payload[key] = [float(v) for v in arr.tolist()]

        payload = {
            "format": CHECKPOINT_FORMAT,
            "hyperparameters": {
                "alpha": float(self.alpha),
                "gamma": float(self.gamma),
                "epsilon": float(self.epsilon),
            },
            "training": {
                "steps": int(self.training_steps),
                "episodes": int(self.training_episodes),
            },
            "q_table": q_payload,
        }
        return write_json_atomic(path, payload)

    @classmethod
    def load(cls, path: str | Path) -> "RouteQAgent":
        """Load a saved RouteQAgent checkpoint from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(
                f"Expected checkpoint format {CHECKPOINT_FORMAT!r}, got {data.get('format') if isinstance(data, dict) else type(data).__name__!r}"
            )
        hp = data.get("hyperparameters", {})
        training = data.get("training", {})
        q_table = data.get("q_table")
        if not isinstance(q_table, dict):
            raise ValueError("Checkpoint missing valid 'q_table' dictionary")
        return cls(
            q=q_table,
            alpha=float(hp.get("alpha", DEFAULT_ALPHA)),
            gamma=float(hp.get("gamma", DEFAULT_GAMMA)),
            epsilon=float(hp.get("epsilon", DEFAULT_EPSILON)),
            training_steps=int(training.get("steps", 0)),
            training_episodes=int(training.get("episodes", 0)),
        )


def train_agent(
    env: Any,
    seed: int,
    *,
    steps: int,
    alpha: float = DEFAULT_ALPHA,
    gamma: float = DEFAULT_GAMMA,
    epsilon: float = DEFAULT_EPSILON,
) -> RouteQAgent:
    """Train a `RouteQAgent` with tabular Q-learning for exactly `steps` environment actions.

    Calls `env.reset(seed=seed)` once at the start, counts every action taken on
    `env.step(...)`, resets immediately after `terminated or truncated`, and
    sets the bootstrap future value to `0.0` whenever `terminated or truncated`.
    Identical Greedy/Planner proposals are treated as a single action.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError(f"steps must be a positive int, got {steps!r}")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"seed must be a nonnegative int, got {seed!r}")

    agent = RouteQAgent(alpha=alpha, gamma=gamma, epsilon=epsilon)
    rng = np.random.default_rng(seed)

    obs, _ = env.reset(seed=seed)
    cur_info: dict[str, Any] | None = None
    episodes_completed = 0

    for step_idx in range(steps):
        if cur_info is None:
            cur_info = extract_route_state(obs)

        state_key = cur_info["state_key"]
        candidates = cur_info["candidates"]
        n_actions = len(candidates)

        q_vals = agent.q.get(state_key)
        if q_vals is None:
            q_vals = np.zeros(n_actions, dtype=np.float64)
            agent.q[state_key] = q_vals

        if n_actions == 1:
            choice_idx = 0
        elif float(rng.random()) < agent.epsilon:
            choice_idx = int(rng.integers(n_actions))
        else:
            choice_idx = int(np.argmax(q_vals))

        action = assert_legal_action(obs, candidates[choice_idx])
        next_obs, reward, terminated, truncated, _ = env.step(action)

        reward_f = float(reward)
        if not math.isfinite(reward_f):
            raise ValueError(f"Non-finite reward at training step {step_idx}: {reward!r}")

        done = bool(terminated or truncated)
        if done:
            next_value = 0.0
            next_info = None
        else:
            next_info = extract_route_state(next_obs)
            next_q = agent.q.get(next_info["state_key"])
            next_value = float(np.max(next_q)) if next_q is not None else 0.0

        td_target = reward_f + agent.gamma * next_value
        q_vals[choice_idx] += agent.alpha * (td_target - q_vals[choice_idx])
        if not np.isfinite(q_vals).all():
            raise FloatingPointError(f"Non-finite Q-values at state {state_key!r}: {q_vals.tolist()}")

        if done:
            episodes_completed += 1
            obs, _ = env.reset()
            cur_info = None
        else:
            obs = next_obs
            cur_info = next_info

    agent.training_steps = steps
    agent.training_episodes = episodes_completed
    return agent


AGENT_CLASS = RouteQAgent

__all__ = [
    "AGENT_CLASS",
    "CHECKPOINT_FORMAT",
    "DEFAULT_ALPHA",
    "DEFAULT_EPSILON",
    "DEFAULT_GAMMA",
    "ROUTE_GREEDY",
    "ROUTE_NAMES",
    "ROUTE_PLANNER",
    "RouteQAgent",
    "SENSITIVE_DAMAGE_THRESHOLD",
    "extract_route_state",
    "train_agent",
]
