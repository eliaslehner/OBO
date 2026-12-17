"""Reward functions and weight specifications for AtomFab 3.18 Y-structure training.

This module provides the three reward functions specified in SWARM_PLAN.md:
- ``shaped``: exact replica of the ``objectives`` cell in ``atomfab/hackathon/starter.ipynb``.
- ``sparse``: completion-only reward returning ``1.0`` on verified success and ``0.0`` otherwise.
- ``damage8``: identical to ``shaped`` except the damage penalty weight is increased from ``4.0`` to ``8.0``.

All reward callables are pure, stateless, immutable, and picklable so each training fit
receives independent reward state with zero shared mutable state across fits or processes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Any, Callable

from atomfab_gym import RewardTransition

REWARD_NAMES: tuple[str, ...] = ("shaped", "sparse", "damage8")

SHAPED_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "distance": 1.0,
        "occupancy": 0.5,
        "completion": 6.0,
        "geometry": 0.2,
        "exposure": 0.08,
        "action": 0.02,
        "damage": 4.0,
    }
)

DAMAGE8_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "distance": 1.0,
        "occupancy": 0.5,
        "completion": 6.0,
        "geometry": 0.2,
        "exposure": 0.08,
        "action": 0.02,
        "damage": 8.0,
    }
)

SPARSE_WEIGHTS: Mapping[str, float] = MappingProxyType({"completion": 1.0})

_REWARD_DESCRIPTIONS: Mapping[str, str] = MappingProxyType(
    {
        "shaped": (
            "Starter notebook shaped reward: distance reduction (+1.0/hop), target occupancy gain "
            "(+0.5/site), filled target-target adjacency gain (+0.2/edge), verified completion (+6.0), "
            "exposure cost (-0.08/unit), per-action cost (-0.02), and damage penalty (-4.0)."
        ),
        "sparse": (
            "Completion-only reward returning 1.0 on verified exact completion (info['success']) "
            "and 0.0 on all other transitions."
        ),
        "damage8": (
            "Damage-penalized ablation of shaped: identical to shaped on every term except the "
            "damage penalty is doubled from -4.0 to -8.0 to isolate damage sensitivity."
        ),
    }
)

_REWARD_WEIGHT_MAPS: Mapping[str, Mapping[str, float]] = MappingProxyType(
    {
        "shaped": SHAPED_WEIGHTS,
        "sparse": SPARSE_WEIGHTS,
        "damage8": DAMAGE8_WEIGHTS,
    }
)

_REWARD_TERM_NAMES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "shaped": ("distance", "occupancy", "geometry", "completion", "exposure", "action", "damage"),
        "sparse": ("custom",),
        "damage8": ("distance", "occupancy", "geometry", "completion", "exposure", "action", "damage"),
    }
)


def filled_edges(state: Mapping[str, Any]) -> int:
    """Count undirected lattice bonds connecting two occupied target sites."""
    filled = state["si_at_site"].astype(bool) & state["target_si"][0].astype(bool)
    return int(filled[state["neighbors"][filled]].sum()) // 2


def _compute_shaped_terms(t: RewardTransition, w: Mapping[str, float]) -> dict[str, float]:
    """Compute signed shaped reward terms matching the starter notebook objectives cell."""
    i = t.info
    terms = {
        "distance": float(-w["distance"] * i["distance_delta"]),
        "occupancy": float(w["occupancy"] * i["occupancy_delta"]),
        "geometry": float(w["geometry"] * (filled_edges(t.current) - filled_edges(t.previous))),
        "completion": float(w["completion"] * i["success"]),
        "exposure": float(-w["exposure"] * i["step_exposure"]),
        "action": float(-w["action"]),
        "damage": float(-w["damage"] * (i["event"] == "damage")),
    }
    if not all(isfinite(value) for value in terms.values()) or not isfinite(sum(terms.values())):
        raise ValueError(f"Non-finite reward terms computed: {terms}")
    return terms


def sparse(t: RewardTransition) -> float:
    """Completion-only reward: 1.0 on verified success, 0.0 otherwise."""
    value = float(bool(t.info["success"]))
    if not isfinite(value):
        raise ValueError(f"Non-finite sparse reward: {value}")
    return value


def shaped(t: RewardTransition) -> dict[str, float]:
    """Starter notebook shaped reward with damage penalty 4.0."""
    return _compute_shaped_terms(t, SHAPED_WEIGHTS)


def damage8(t: RewardTransition) -> dict[str, float]:
    """Shaped reward ablation with damage penalty increased from 4.0 to 8.0."""
    return _compute_shaped_terms(t, DAMAGE8_WEIGHTS)


@dataclass(frozen=True)
class ShapedRewardWeights:
    """Immutable, picklable weight bundle for a shaped reward callable."""

    distance: float = 1.0
    occupancy: float = 0.5
    completion: float = 6.0
    geometry: float = 0.2
    exposure: float = 0.08
    action: float = 0.02
    damage: float = 4.0

    def __post_init__(self) -> None:
        for field_name, value in self.as_dict().items():
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"Reward weight {field_name!r} must be finite and nonnegative, got {value!r}")

    def as_dict(self) -> dict[str, float]:
        """Return a fresh dictionary copy of the weights."""
        return {
            "distance": float(self.distance),
            "occupancy": float(self.occupancy),
            "completion": float(self.completion),
            "geometry": float(self.geometry),
            "exposure": float(self.exposure),
            "action": float(self.action),
            "damage": float(self.damage),
        }


@dataclass(frozen=True)
class ShapedRewardCallable:
    """Stateless, immutable, picklable callable wrapping a fresh shaped weight set."""

    name: str
    weights: ShapedRewardWeights
    description: str

    def __call__(self, t: RewardTransition) -> dict[str, float]:
        return _compute_shaped_terms(t, self.weights.as_dict())

    def weights_dict(self) -> dict[str, float]:
        return self.weights.as_dict()


@dataclass(frozen=True)
class SparseRewardCallable:
    """Stateless, immutable, picklable callable for the sparse completion reward."""

    name: str = "sparse"
    description: str = _REWARD_DESCRIPTIONS["sparse"]

    def __call__(self, t: RewardTransition) -> float:
        return sparse(t)

    def weights_dict(self) -> dict[str, float]:
        return dict(SPARSE_WEIGHTS)


RewardCallable = Callable[[RewardTransition], float | dict[str, float]]


def _validate_reward_name(name: str) -> str:
    if not isinstance(name, str) or name not in REWARD_NAMES:
        raise ValueError(f"Unknown reward {name!r}; expected one of {REWARD_NAMES}")
    return name


def get_reward_weights(name: str) -> dict[str, float]:
    """Return a fresh dictionary of reward weights for reporting and logging."""
    key = _validate_reward_name(name)
    return dict(_REWARD_WEIGHT_MAPS[key])


def get_reward_spec(name: str) -> dict[str, Any]:
    """Return a fresh JSON-serializable metadata dictionary describing a reward."""
    key = _validate_reward_name(name)
    return {
        "name": key,
        "description": _REWARD_DESCRIPTIONS[key],
        "weights": get_reward_weights(key),
        "terms": list(_REWARD_TERM_NAMES[key]),
        "return_type": "float" if key == "sparse" else "dict[str, float]",
    }


def all_reward_specs() -> dict[str, dict[str, Any]]:
    """Return fresh metadata dictionaries for every registered reward."""
    return {name: get_reward_spec(name) for name in REWARD_NAMES}


def get_reward_fn(name: str) -> RewardCallable:
    """Return a fresh, independent, stateless reward callable for a training fit."""
    key = _validate_reward_name(name)
    if key == "sparse":
        return SparseRewardCallable(name="sparse", description=_REWARD_DESCRIPTIONS["sparse"])
    if key == "shaped":
        return ShapedRewardCallable(
            name="shaped",
            weights=ShapedRewardWeights(**SHAPED_WEIGHTS),
            description=_REWARD_DESCRIPTIONS["shaped"],
        )
    return ShapedRewardCallable(
        name="damage8",
        weights=ShapedRewardWeights(**DAMAGE8_WEIGHTS),
        description=_REWARD_DESCRIPTIONS["damage8"],
    )


__all__ = [
    "DAMAGE8_WEIGHTS",
    "REWARD_NAMES",
    "SHAPED_WEIGHTS",
    "SPARSE_WEIGHTS",
    "RewardCallable",
    "ShapedRewardCallable",
    "ShapedRewardWeights",
    "SparseRewardCallable",
    "all_reward_specs",
    "damage8",
    "filled_edges",
    "get_reward_fn",
    "get_reward_spec",
    "get_reward_weights",
    "shaped",
    "sparse",
]
