"""Linear on-policy SARSA agent over all legal joint (slot, neighbor, dose) commands.

This module implements ``JointSarsaAgent`` and ``train_agent(env, seed, *, steps)``
conforming to ``y_lab.contract``. The policy scores every legal joint command using
scaled, domain-grounded features computed strictly from public observations (without
taking extra simulator steps) and updates weights with true on-policy SARSA.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from atomfab_gym import decode_action, legal_actions, silicon_sites

from .contract import write_json_atomic


CHECKPOINT_FORMAT = "y_lab-joint-sarsa-v1"

# Fixed hyperparameters across all reward functions (SWARM_PLAN.md).
DEFAULT_ALPHA = 0.02
DEFAULT_GAMMA = 0.95
DEFAULT_EPSILON = 0.25
# Generous safety clip for TD error; never activates on normal AtomFab rewards
# (where |td_error| < 15) while guarding against numerical blow-up on extreme inputs.
DEFAULT_TD_CLIP = 50.0

# Reference scaling constants matching config.json budgets (actions=18, exposure=32).
ACTIONS_SCALE = 18.0
EXPOSURE_SCALE = 32.0
LOW_ACTIONS_THRESHOLD = 3
LOW_EXPOSURE_THRESHOLD = 6
SENSITIVE_DAMAGE_THRESHOLD = 0.1

FEATURE_NAMES: tuple[str, ...] = (
    "bias",
    "expected_distance_reduction",
    "intended_distance_reduction",
    "expected_risk_distance_reduction",
    "expected_completion_prob",
    "focus_is_target",
    "origin_is_target",
    "expected_occupancy_gain",
    "unfilled_target_fraction",
    "expected_bond_gain",
    "exchange_prob",
    "unintended_prob",
    "damage_prob",
    "miss_prob",
    "focus_is_sensitive",
    "dose_scaled",
    "dose_is_2",
    "dose_is_3",
    "remaining_actions_ratio",
    "remaining_exposure_ratio",
    "low_actions",
    "low_exposure",
    "dose_x_expected_distance_reduction",
    "dose_x_damage_prob",
    "dose_x_remaining_exposure_ratio",
    "dose_x_unfilled_target_fraction",
    "dose_x_focus_is_target",
    "dose_x_low_actions",
    "dose_x_low_exposure",
)

NUM_FEATURES = len(FEATURE_NAMES)


def _check_finite(array: np.ndarray, label: str) -> None:
    if not np.isfinite(array).all():
        raise FloatingPointError(f"Nonfinite values detected in {label}")


@lru_cache(maxsize=16)
def _cached_distance_table(
    neighbor_bytes: bytes,
    protected_bytes: bytes,
    targets: tuple[int, ...],
    entry_bytes: bytes | None,
) -> np.ndarray:
    """Compute and cache N x K shortest-path distances to target sites on the editable graph."""
    neighbors = np.frombuffer(neighbor_bytes, dtype=np.int32).reshape(-1, 3)
    protected = np.frombuffer(protected_bytes, dtype=bool)
    num_sites = len(neighbors)
    origins, directions = np.where(neighbors >= 0)
    destinations = neighbors[origins, directions]
    allowed = ~(protected[origins] | protected[destinations])
    origins = origins[allowed]
    destinations = destinations[allowed]

    if entry_bytes is None:
        weights = np.ones(len(origins), dtype=np.float64)
        graph = csr_matrix((weights, (origins, destinations)), shape=(num_sites, num_sites))
        table = shortest_path(graph, directed=False, unweighted=True, indices=list(targets)).T
        fallback = float(num_sites + 1)
    else:
        entry_cost = np.frombuffer(entry_bytes, dtype=np.float64)
        weights = entry_cost[destinations]
        graph = csr_matrix((weights, (origins, destinations)), shape=(num_sites, num_sites))
        table = np.empty((num_sites, len(targets)), dtype=np.float64)
        for start in range(0, num_sites, 32):
            rows = np.arange(start, min(start + 32, num_sites))
            table[rows] = shortest_path(graph, directed=True, indices=rows)[:, targets]
        finite_entry = entry_cost[np.isfinite(entry_cost)]
        max_step = float(np.max(finite_entry)) if len(finite_entry) else 1.0
        fallback = float((num_sites + 1) * max(max_step, 1.0))

    if not np.isfinite(table).all():
        table = np.where(np.isfinite(table), table, fallback)
    return np.ascontiguousarray(table, dtype=np.float64)


def _matching_cost(table: np.ndarray, occupied_sites: np.ndarray) -> float:
    """Exact minimum-weight bipartite assignment cost from occupied sites to targets."""
    if len(occupied_sites) == 0 or table.shape[1] == 0:
        return 0.0
    sub = table[occupied_sites]
    rows, cols = linear_sum_assignment(sub)
    return float(sub[rows, cols].sum())


def _risk_entry_costs(site_rates: np.ndarray) -> np.ndarray:
    """Per-site risk-weighted entry cost matching atomfab_gym.agents.controllers."""
    rates = np.asarray(site_rates, dtype=np.float64)
    doses = np.arange(1, rates.shape[1] + 1, dtype=np.float64)[None, :]
    # exposure_cost(dose, damage, unintended) = dose + 0.7 + 22 * damage + 2 * unintended
    costs = doses + 0.7 + 22.0 * rates[:, :, 2] + 2.0 * rates[:, :, 1]
    return np.min(costs / np.maximum(rates[:, :, 0], 1e-6), axis=1)


def extract_legal_features(
    obs: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Compute feature matrix ``Phi`` of shape ``(M, NUM_FEATURES)`` for all legal actions.

    Uses only public observations and persistent silicon slot order via ``silicon_sites(obs)``.
    Returns ``(legal_action_ids, feature_matrix, action_metadata)``.
    """
    legal = np.asarray(legal_actions(obs), dtype=np.int64)
    if len(legal) == 0:
        raise ValueError("No legal actions available in observation")

    sites = np.asarray(silicon_sites(obs), dtype=np.int64)
    neighbors = np.asarray(obs["neighbors"], dtype=np.int32)
    protected = np.asarray(obs["protected"], dtype=bool)
    si_at_site = np.asarray(obs["si_at_site"], dtype=bool)
    target_mask = np.asarray(obs["target_si"][0], dtype=bool)
    targets = tuple(int(t) for t in np.flatnonzero(target_mask))
    site_rates = np.asarray(obs["site_rates"], dtype=np.float64)
    _check_finite(site_rates, "obs['site_rates']")

    budget = np.asarray(obs["budget"], dtype=np.float64)
    _check_finite(budget, "obs['budget']")
    remaining_actions = float(budget[0])
    remaining_exposure = float(budget[1])
    remaining_actions_ratio = float(np.clip(remaining_actions / ACTIONS_SCALE, 0.0, 1.0))
    remaining_exposure_ratio = float(np.clip(remaining_exposure / EXPOSURE_SCALE, 0.0, 1.0))
    low_actions = 1.0 if remaining_actions <= LOW_ACTIONS_THRESHOLD else 0.0
    low_exposure = 1.0 if remaining_exposure <= LOW_EXPOSURE_THRESHOLD else 0.0

    num_targets = max(1, len(targets))
    filled_now = si_at_site & target_mask
    unfilled_targets = int(np.count_nonzero(target_mask & ~si_at_site))
    unfilled_target_fraction = float(unfilled_targets / num_targets)

    # Cached unweighted and risk-weighted shortest-path tables on the editable graph.
    neighbor_bytes = np.ascontiguousarray(neighbors, dtype=np.int32).tobytes()
    protected_bytes = np.ascontiguousarray(protected, dtype=bool).tobytes()
    entry_cost = _risk_entry_costs(site_rates)
    editable_entry = entry_cost[~protected]
    risk_scale = float(np.median(editable_entry)) if len(editable_entry) else 1.0
    if not np.isfinite(risk_scale) or risk_scale <= 0.0:
        risk_scale = 1.0

    hops = _cached_distance_table(neighbor_bytes, protected_bytes, targets, None)
    risk_hops = _cached_distance_table(
        neighbor_bytes,
        protected_bytes,
        targets,
        np.ascontiguousarray(entry_cost, dtype=np.float64).tobytes(),
    )

    dist_now = _matching_cost(hops, sites)
    risk_dist_now = _matching_cost(risk_hops, sites)

    # Decode legal actions and collect distinct slots that have legal moves.
    decoded: list[tuple[int, int, int]] = [decode_action(int(a)) for a in legal]
    active_slots = {slot for slot, _, _ in decoded}

    # Precompute eligible carbon neighbors and per-move transition deltas once per (slot, dest).
    eligible_by_slot: dict[int, list[int]] = {}
    move_metrics: dict[tuple[int, int], tuple[float, float, float, float, float]] = {}

    for slot in active_slots:
        origin = int(sites[slot])
        eligible: list[int] = []
        for nb in neighbors[origin]:
            nb_i = int(nb)
            if nb_i >= 0 and not protected[nb_i] and not si_at_site[nb_i]:
                eligible.append(nb_i)
        eligible_by_slot[slot] = eligible

        origin_is_target = bool(target_mask[origin])
        for dest in eligible:
            moved = sites.copy()
            moved[slot] = dest
            dist_after = _matching_cost(hops, moved)
            risk_dist_after = _matching_cost(risk_hops, moved)

            dist_delta = float(np.clip(dist_now - dist_after, -1.0, 1.0))
            risk_delta = float(np.clip((risk_dist_now - risk_dist_after) / risk_scale, -1.0, 1.0))
            occ_delta = float(int(target_mask[dest]) - int(origin_is_target))

            # Exact change in filled target-target bonds when swapping origin (Si) with dest (C).
            lost_bonds = (
                sum(1 for nb in neighbors[origin] if int(nb) >= 0 and int(nb) != dest and filled_now[int(nb)])
                if origin_is_target
                else 0
            )
            gained_bonds = (
                sum(1 for nb in neighbors[dest] if int(nb) >= 0 and int(nb) != origin and filled_now[int(nb)])
                if target_mask[dest]
                else 0
            )
            bond_delta_scaled = float(np.clip((gained_bonds - lost_bonds) / 3.0, -1.0, 1.0))
            completes = 1.0 if (dist_after == 0.0 and dist_now > 0.0) else 0.0

            move_metrics[(slot, dest)] = (
                dist_delta,
                risk_delta,
                occ_delta,
                bond_delta_scaled,
                completes,
            )

    features = np.empty((len(legal), NUM_FEATURES), dtype=np.float64)
    metadata: list[dict[str, Any]] = []

    for row, (act, (slot, neighbor_idx, dose)) in enumerate(zip(legal, decoded)):
        origin = int(sites[slot])
        focus = int(neighbors[origin, neighbor_idx])
        if (slot, focus) not in move_metrics:
            # Defensive fallback if a synthetic mask marks an unusual site legal.
            moved = sites.copy()
            moved[slot] = focus
            dist_after = _matching_cost(hops, moved)
            risk_dist_after = _matching_cost(risk_hops, moved)
            move_metrics[(slot, focus)] = (
                float(np.clip(dist_now - dist_after, -1.0, 1.0)),
                float(np.clip((risk_dist_now - risk_dist_after) / risk_scale, -1.0, 1.0)),
                float(int(target_mask[focus]) - int(target_mask[origin])),
                0.0,
                1.0 if (dist_after == 0.0 and dist_now > 0.0) else 0.0,
            )

        intended_dist, intended_risk, intended_occ, intended_bond, intended_comp = move_metrics[(slot, focus)]

        rates = site_rates[focus, dose - 1]
        p_exchange = float(rates[0])
        p_unintended_raw = float(rates[1])
        p_damage = float(rates[2])
        p_miss_raw = float(rates[3])

        alternatives = [nb for nb in eligible_by_slot.get(slot, ()) if nb != focus]
        if alternatives:
            p_unintended = p_unintended_raw
            p_miss = p_miss_raw
            inv_n = 1.0 / len(alternatives)
            alt_dist = sum(move_metrics[(slot, nb)][0] for nb in alternatives) * inv_n
            alt_risk = sum(move_metrics[(slot, nb)][1] for nb in alternatives) * inv_n
            alt_occ = sum(move_metrics[(slot, nb)][2] for nb in alternatives) * inv_n
            alt_bond = sum(move_metrics[(slot, nb)][3] for nb in alternatives) * inv_n
            alt_comp = sum(move_metrics[(slot, nb)][4] for nb in alternatives) * inv_n
        else:
            # Matches simulator law: unintended channel collapses to miss if no alternative exists.
            p_unintended = 0.0
            p_miss = p_miss_raw + p_unintended_raw
            alt_dist = alt_risk = alt_occ = alt_bond = alt_comp = 0.0

        expected_dist = p_exchange * intended_dist + p_unintended * alt_dist
        expected_risk = p_exchange * intended_risk + p_unintended * alt_risk
        expected_occ = p_exchange * intended_occ + p_unintended * alt_occ
        expected_bond = p_exchange * intended_bond + p_unintended * alt_bond
        expected_comp = p_exchange * intended_comp + p_unintended * alt_comp

        focus_is_target = 1.0 if target_mask[focus] else 0.0
        origin_is_target = 1.0 if target_mask[origin] else 0.0
        focus_is_sensitive = 1.0 if float(site_rates[focus, 0, 2]) > SENSITIVE_DAMAGE_THRESHOLD else 0.0

        dose_scaled = float(dose / 3.0)
        dose_is_2 = 1.0 if dose == 2 else 0.0
        dose_is_3 = 1.0 if dose == 3 else 0.0

        features[row] = (
            1.0,  # bias
            expected_dist,
            intended_dist,
            expected_risk,
            expected_comp,
            focus_is_target,
            origin_is_target,
            expected_occ,
            unfilled_target_fraction,
            expected_bond,
            p_exchange,
            p_unintended,
            p_damage,
            p_miss,
            focus_is_sensitive,
            dose_scaled,
            dose_is_2,
            dose_is_3,
            remaining_actions_ratio,
            remaining_exposure_ratio,
            low_actions,
            low_exposure,
            dose_scaled * expected_dist,
            dose_scaled * p_damage,
            dose_scaled * remaining_exposure_ratio,
            dose_scaled * unfilled_target_fraction,
            dose_scaled * focus_is_target,
            dose_scaled * low_actions,
            dose_scaled * low_exposure,
        )

        metadata.append(
            {
                "action": int(act),
                "slot": int(slot),
                "neighbor": int(neighbor_idx),
                "dose": int(dose),
                "origin_site": origin,
                "focus_site": focus,
                "focus_is_target": bool(target_mask[focus]),
                "origin_is_target": bool(target_mask[origin]),
                "focus_is_sensitive": bool(focus_is_sensitive > 0.5),
                "site_rates": {
                    "exchange": p_exchange,
                    "unintended": p_unintended,
                    "damage": p_damage,
                    "miss": p_miss,
                },
            }
        )

    _check_finite(features, "feature matrix phi(obs, a)")
    return legal, features, metadata


def feature_vector(obs: Mapping[str, Any], action: int) -> np.ndarray:
    """Return the feature vector ``phi(obs, action)`` for a single legal action."""
    legal, features, _ = extract_legal_features(obs)
    matches = np.flatnonzero(legal == int(action))
    if len(matches) == 0:
        raise ValueError(f"Action {action} is not in legal_actions(obs): {legal.tolist()}")
    return features[int(matches[0])].copy()


class JointSarsaAgent:
    """Linear on-policy SARSA agent scoring all legal joint ``(slot, neighbor, dose)`` commands."""

    feature_names: tuple[str, ...] = FEATURE_NAMES

    def __init__(
        self,
        weights: np.ndarray | None = None,
        *,
        alpha: float = DEFAULT_ALPHA,
        gamma: float = DEFAULT_GAMMA,
        epsilon: float = DEFAULT_EPSILON,
        td_clip: float | None = DEFAULT_TD_CLIP,
        training_stats: Mapping[str, Any] | None = None,
    ) -> None:
        if not np.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"alpha must be finite and positive, got {alpha!r}")
        if not np.isfinite(gamma) or not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma!r}")
        if not np.isfinite(epsilon) or not (0.0 <= epsilon <= 1.0):
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon!r}")
        if td_clip is not None and (not np.isfinite(td_clip) or td_clip <= 0.0):
            raise ValueError(f"td_clip must be None or a positive finite float, got {td_clip!r}")

        if weights is None:
            w = np.zeros(NUM_FEATURES, dtype=np.float64)
        else:
            w = np.asarray(weights, dtype=np.float64).copy()
            if w.shape != (NUM_FEATURES,):
                raise ValueError(f"Expected weights of shape ({NUM_FEATURES},), got {w.shape}")
            _check_finite(w, "initial weights")

        self.weights: np.ndarray = w
        self.alpha: float = float(alpha)
        self.gamma: float = float(gamma)
        self.epsilon: float = float(epsilon)
        self.td_clip: float | None = None if td_clip is None else float(td_clip)
        self._calls: int = 0
        self._training_stats: dict[str, Any] = dict(training_stats) if training_stats is not None else {}

    def reset(self) -> None:
        """Reset episode-local state (inference is stateless; learned weights are preserved)."""
        return None

    def q_from_features(self, phi: np.ndarray) -> float:
        """Compute Q(s, a) = w^T phi with explicit nonfinite checks."""
        _check_finite(self.weights, "weights")
        _check_finite(phi, "features")
        q_val = float(np.dot(self.weights, phi))
        if not np.isfinite(q_val):
            raise FloatingPointError(f"Nonfinite Q-value computed: {q_val!r}")
        return q_val

    def score_legal_actions(
        self,
        obs: Mapping[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Compute Q-values for every legal action in ``obs``."""
        _check_finite(self.weights, "weights")
        legal, features, metadata = extract_legal_features(obs)
        q_values = features @ self.weights
        _check_finite(q_values, "Q-values")
        return legal, q_values, features, metadata

    def select_action_epsilon_greedy(
        self,
        obs: Mapping[str, Any],
        *,
        rng: np.random.Generator,
        epsilon: float | None = None,
    ) -> tuple[int, np.ndarray, float]:
        """Select a legal action using epsilon-greedy exploration for training."""
        eps = self.epsilon if epsilon is None else float(epsilon)
        legal, q_values, features, _ = self.score_legal_actions(obs)
        if eps > 0.0 and rng.random() < eps:
            idx = int(rng.integers(len(legal)))
        else:
            # Break exact greedy ties uniformly during training so w=0 explores all legal actions
            # (evaluation in __call__ always breaks ties deterministically by smallest action ID).
            max_q = float(np.max(q_values))
            tied = np.flatnonzero(q_values >= max_q - 1e-12)
            idx = int(rng.choice(tied)) if len(tied) > 1 else int(tied[0])
        return int(legal[idx]), features[idx], float(q_values[idx])

    def update_from_transition(
        self,
        phi: np.ndarray,
        q_sa: float,
        reward: float,
        next_q: float,
        *,
        done: bool = False,
    ) -> tuple[float, bool]:
        """Apply one linear SARSA TD update with nonfinite guards.

        When ``done`` is True (terminated or truncated), the bootstrap term is strictly zero.
        Returns ``(applied_td_error, was_clipped)``.
        """
        _check_finite(self.weights, "weights before update")
        _check_finite(phi, "transition features")
        if not np.isfinite(q_sa) or not np.isfinite(reward) or not np.isfinite(next_q):
            raise FloatingPointError(
                f"Nonfinite scalar in SARSA update: q_sa={q_sa!r}, reward={reward!r}, next_q={next_q!r}"
            )
        target = float(reward) if done else float(reward + self.gamma * next_q)
        td_error = float(target - q_sa)
        if not np.isfinite(target) or not np.isfinite(td_error):
            raise FloatingPointError(f"Nonfinite TD target/error: target={target!r}, td_error={td_error!r}")

        was_clipped = False
        applied_td = td_error
        if self.td_clip is not None and abs(td_error) > self.td_clip:
            applied_td = float(np.clip(td_error, -self.td_clip, self.td_clip))
            was_clipped = True

        updated = self.weights + (self.alpha * applied_td) * phi
        _check_finite(updated, "weights after update")
        self.weights = updated
        return applied_td, was_clipped

    def __call__(self, obs: Mapping[str, Any]) -> int:
        """Deterministically choose the highest-scoring legal command (smallest ID breaks ties)."""
        legal, q_values, _, _ = self.score_legal_actions(obs)
        best_idx = int(np.argmax(q_values))
        self._calls += 1
        return int(legal[best_idx])

    def diagnostics(self) -> dict[str, Any]:
        """Return JSON-serializable diagnostics for logging and verification."""
        _check_finite(self.weights, "weights")
        return {
            "calls": int(self._calls),
            "weight_norm": float(np.linalg.norm(self.weights)),
            "max_abs_weight": float(np.max(np.abs(self.weights))),
            "num_features": NUM_FEATURES,
            "feature_names": list(self.feature_names),
            "hyperparameters": {
                "alpha": float(self.alpha),
                "gamma": float(self.gamma),
                "epsilon": float(self.epsilon),
                "td_clip": self.td_clip,
            },
            "training": dict(self._training_stats),
        }

    def explain_decision(self, obs: Mapping[str, Any], *, top_k: int = 5) -> dict[str, Any]:
        """Explain both the chosen move ``(slot, neighbor)`` and chosen ``dose`` for ``obs``."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")
        legal, q_values, features, metadata = self.score_legal_actions(obs)
        best_idx = int(np.argmax(q_values))
        chosen_meta = metadata[best_idx]
        chosen_q = float(q_values[best_idx])
        chosen_phi = features[best_idx]
        chosen_contribs = chosen_phi * self.weights

        contributions = {
            name: {
                "value": float(chosen_phi[i]),
                "weight": float(self.weights[i]),
                "contribution": float(chosen_contribs[i]),
            }
            for i, name in enumerate(self.feature_names)
        }
        top_order = np.argsort(-np.abs(chosen_contribs))[:top_k]
        top_contributors = [
            {
                "feature": self.feature_names[int(i)],
                "value": float(chosen_phi[int(i)]),
                "weight": float(self.weights[int(i)]),
                "contribution": float(chosen_contribs[int(i)]),
            }
            for i in top_order
        ]

        def _diff_breakdown(other_idx: int) -> list[dict[str, Any]]:
            other_phi = features[other_idx]
            other_contribs = other_phi * self.weights
            deltas = chosen_contribs - other_contribs
            order = np.argsort(-np.abs(deltas))[:top_k]
            return [
                {
                    "feature": self.feature_names[int(i)],
                    "chosen_value": float(chosen_phi[int(i)]),
                    "runner_up_value": float(other_phi[int(i)]),
                    "weight": float(self.weights[int(i)]),
                    "delta_contribution": float(deltas[int(i)]),
                }
                for i in order
                if abs(float(deltas[int(i)])) > 1e-12
            ]

        chosen_move = (chosen_meta["slot"], chosen_meta["neighbor"])

        # Overall runner-up across all legal commands.
        other_indices = [i for i in range(len(legal)) if i != best_idx]
        if other_indices:
            ru_idx = max(other_indices, key=lambda i: (float(q_values[i]), -int(legal[i])))
            runner_up_overall: dict[str, Any] | None = {
                "action": int(legal[ru_idx]),
                "command": metadata[ru_idx],
                "q_value": float(q_values[ru_idx]),
                "q_margin": float(chosen_q - q_values[ru_idx]),
                "top_differences": _diff_breakdown(ru_idx),
            }
        else:
            runner_up_overall = None

        # Best competing move (different (slot, neighbor)).
        other_move_indices = [
            i for i in range(len(legal))
            if (metadata[i]["slot"], metadata[i]["neighbor"]) != chosen_move
        ]
        if other_move_indices:
            ru_move_idx = max(other_move_indices, key=lambda i: (float(q_values[i]), -int(legal[i])))
            move_diffs = _diff_breakdown(ru_move_idx)
            ru_move_meta = metadata[ru_move_idx]
            move_margin = float(chosen_q - q_values[ru_move_idx])
            top_move_reason = (
                ", ".join(f"{d['feature']} ({d['delta_contribution']:+.3f})" for d in move_diffs[:3])
                if move_diffs
                else "tie-break by smaller action index"
            )
            move_summary = (
                f"Move (slot={chosen_meta['slot']}, neighbor={chosen_meta['neighbor']}, "
                f"site {chosen_meta['origin_site']}->{chosen_meta['focus_site']}) beats best alternative move "
                f"(slot={ru_move_meta['slot']}, neighbor={ru_move_meta['neighbor']}, "
                f"site {ru_move_meta['origin_site']}->{ru_move_meta['focus_site']}) by {move_margin:+.3f} Q, "
                f"driven by {top_move_reason}."
            )
            move_explanation: dict[str, Any] = {
                "chosen_move": {
                    "slot": chosen_meta["slot"],
                    "neighbor": chosen_meta["neighbor"],
                    "origin_site": chosen_meta["origin_site"],
                    "focus_site": chosen_meta["focus_site"],
                    "focus_is_target": chosen_meta["focus_is_target"],
                    "focus_is_sensitive": chosen_meta["focus_is_sensitive"],
                },
                "runner_up_move": {
                    "action": int(legal[ru_move_idx]),
                    "slot": ru_move_meta["slot"],
                    "neighbor": ru_move_meta["neighbor"],
                    "origin_site": ru_move_meta["origin_site"],
                    "focus_site": ru_move_meta["focus_site"],
                    "dose": ru_move_meta["dose"],
                    "q_value": float(q_values[ru_move_idx]),
                },
                "q_margin": move_margin,
                "top_differences": move_diffs,
                "summary": move_summary,
            }
        else:
            move_summary = (
                f"Move (slot={chosen_meta['slot']}, neighbor={chosen_meta['neighbor']}, "
                f"site {chosen_meta['origin_site']}->{chosen_meta['focus_site']}) is the only legal move."
            )
            move_explanation = {
                "chosen_move": {
                    "slot": chosen_meta["slot"],
                    "neighbor": chosen_meta["neighbor"],
                    "origin_site": chosen_meta["origin_site"],
                    "focus_site": chosen_meta["focus_site"],
                    "focus_is_target": chosen_meta["focus_is_target"],
                    "focus_is_sensitive": chosen_meta["focus_is_sensitive"],
                },
                "runner_up_move": None,
                "q_margin": None,
                "top_differences": [],
                "summary": move_summary,
            }

        # Competing doses for the exact same (slot, neighbor) move.
        same_move_indices = [
            i for i in range(len(legal))
            if (metadata[i]["slot"], metadata[i]["neighbor"]) == chosen_move
        ]
        same_move_doses = [
            {
                "dose": metadata[i]["dose"],
                "action": int(legal[i]),
                "q_value": float(q_values[i]),
                "site_rates": metadata[i]["site_rates"],
            }
            for i in same_move_indices
        ]
        other_dose_indices = [i for i in same_move_indices if i != best_idx]
        if other_dose_indices:
            ru_dose_idx = max(other_dose_indices, key=lambda i: (float(q_values[i]), -int(legal[i])))
            dose_diffs = _diff_breakdown(ru_dose_idx)
            ru_dose_meta = metadata[ru_dose_idx]
            dose_margin = float(chosen_q - q_values[ru_dose_idx])
            top_dose_reason = (
                ", ".join(f"{d['feature']} ({d['delta_contribution']:+.3f})" for d in dose_diffs[:3])
                if dose_diffs
                else "tie-break by smaller dose/action index"
            )
            dose_summary = (
                f"Dose {chosen_meta['dose']} beats dose {ru_dose_meta['dose']} on the same move by "
                f"{dose_margin:+.3f} Q (exchange={chosen_meta['site_rates']['exchange']:.2f}, "
                f"damage={chosen_meta['site_rates']['damage']:.3f}), driven by {top_dose_reason}."
            )
            dose_explanation: dict[str, Any] = {
                "chosen_dose": chosen_meta["dose"],
                "same_move_doses": same_move_doses,
                "runner_up_dose": {
                    "action": int(legal[ru_dose_idx]),
                    "dose": ru_dose_meta["dose"],
                    "q_value": float(q_values[ru_dose_idx]),
                    "site_rates": ru_dose_meta["site_rates"],
                },
                "q_margin": dose_margin,
                "top_differences": dose_diffs,
                "summary": dose_summary,
            }
        else:
            dose_summary = (
                f"Dose {chosen_meta['dose']} is the only affordable/legal dose for this move "
                f"(remaining exposure={int(obs['budget'][1])})."
            )
            dose_explanation = {
                "chosen_dose": chosen_meta["dose"],
                "same_move_doses": same_move_doses,
                "runner_up_dose": None,
                "q_margin": None,
                "top_differences": [],
                "summary": dose_summary,
            }

        return {
            "chosen_action": int(legal[best_idx]),
            "chosen_command": chosen_meta,
            "chosen_q": chosen_q,
            "legal_action_count": int(len(legal)),
            "top_contributors": top_contributors,
            "contributions": contributions,
            "move_explanation": move_explanation,
            "dose_explanation": dose_explanation,
            "runner_up_overall": runner_up_overall,
            "summary": f"{move_summary} {dose_summary}",
        }

    def save(self, path: str | Path) -> Path:
        """Save weights, feature names, hyperparameters, and training stats as portable JSON."""
        _check_finite(self.weights, "weights")
        payload = {
            "format": CHECKPOINT_FORMAT,
            "feature_names": list(self.feature_names),
            "weights": [float(w) for w in self.weights.tolist()],
            "hyperparameters": {
                "alpha": float(self.alpha),
                "gamma": float(self.gamma),
                "epsilon": float(self.epsilon),
                "td_clip": self.td_clip,
            },
            "training": dict(self._training_stats),
        }
        return write_json_atomic(path, payload)

    @classmethod
    def load(cls, path: str | Path) -> "JointSarsaAgent":
        """Load a saved ``JointSarsaAgent`` checkpoint and validate schema and finiteness."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(
                f"Expected checkpoint format {CHECKPOINT_FORMAT!r}, got {data.get('format')!r}"
            )
        feature_names = tuple(data.get("feature_names", ()))
        if feature_names != FEATURE_NAMES:
            raise ValueError(
                f"Checkpoint feature_names mismatch: expected {len(FEATURE_NAMES)} canonical features"
            )
        weights = np.asarray(data["weights"], dtype=np.float64)
        _check_finite(weights, "loaded weights")
        hp = data.get("hyperparameters", {})
        return cls(
            weights=weights,
            alpha=float(hp.get("alpha", DEFAULT_ALPHA)),
            gamma=float(hp.get("gamma", DEFAULT_GAMMA)),
            epsilon=float(hp.get("epsilon", DEFAULT_EPSILON)),
            td_clip=hp.get("td_clip", DEFAULT_TD_CLIP),
            training_stats=data.get("training", {}),
        )


AGENT_CLASS = JointSarsaAgent


def train_agent(
    env: Any,
    seed: int,
    *,
    steps: int,
    alpha: float = DEFAULT_ALPHA,
    gamma: float = DEFAULT_GAMMA,
    epsilon: float = DEFAULT_EPSILON,
    td_clip: float | None = DEFAULT_TD_CLIP,
) -> JointSarsaAgent:
    """Train a ``JointSarsaAgent`` with true on-policy linear SARSA for exactly ``steps`` actions.

    On every non-terminal step, the next action ``next_action`` selected by the epsilon-greedy
    behavior policy is used both to form the SARSA TD target ``r + gamma * Q(s', a')`` and as
    the exact action executed on the following environment step. When ``terminated or truncated``
    is True, the bootstrap value is strictly zero and the environment is reset before continuing.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError(f"steps must be a positive int, got {steps!r}")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"seed must be a nonnegative int, got {seed!r}")

    agent = JointSarsaAgent(alpha=alpha, gamma=gamma, epsilon=epsilon, td_clip=td_clip)
    rng = np.random.default_rng(seed)

    obs, _ = env.reset(seed=seed)
    action, phi, q_sa = agent.select_action_epsilon_greedy(obs, rng=rng, epsilon=epsilon)

    steps_taken = 0
    episodes_completed = 0
    clipped_updates = 0

    for _ in range(steps):
        next_obs, reward, terminated, truncated, _ = env.step(action)
        steps_taken += 1
        r = float(reward)
        if not np.isfinite(r):
            raise FloatingPointError(f"Nonfinite reward received during training: {reward!r}")

        done = bool(terminated or truncated)
        if done:
            _, was_clipped = agent.update_from_transition(phi, q_sa, r, 0.0, done=True)
            clipped_updates += int(was_clipped)
            episodes_completed += 1
            if steps_taken < steps:
                obs, _ = env.reset()
                action, phi, q_sa = agent.select_action_epsilon_greedy(obs, rng=rng, epsilon=epsilon)
        else:
            next_action, next_phi, next_q = agent.select_action_epsilon_greedy(
                next_obs, rng=rng, epsilon=epsilon
            )
            _, was_clipped = agent.update_from_transition(phi, q_sa, r, next_q, done=False)
            clipped_updates += int(was_clipped)

            obs = next_obs
            action = next_action
            phi = next_phi
            # Re-evaluate Q(next_obs, next_action) under the updated weights for the next TD update.
            q_sa = agent.q_from_features(phi)

    agent._training_stats = {
        "seed": int(seed),
        "steps": int(steps_taken),
        "episodes_completed": int(episodes_completed),
        "updates": int(steps_taken),
        "clipped_updates": int(clipped_updates),
    }
    return agent


__all__ = [
    "AGENT_CLASS",
    "CHECKPOINT_FORMAT",
    "DEFAULT_ALPHA",
    "DEFAULT_EPSILON",
    "DEFAULT_GAMMA",
    "DEFAULT_TD_CLIP",
    "FEATURE_NAMES",
    "JointSarsaAgent",
    "NUM_FEATURES",
    "extract_legal_features",
    "feature_vector",
    "train_agent",
]
