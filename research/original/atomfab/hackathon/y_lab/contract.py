"""Shared interface, configuration, controls, job planning, and provenance for y_lab."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import importlib
from importlib.metadata import PackageNotFoundError, version as pkg_version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from atomfab_gym import (
    FabricationEnv,
    RunSettings,
    StructureDesign,
    decode_action,
    encode_action,
    legal_actions,
    silicon_sites,
)
from atomfab_gym.agents.controllers import public_action
from atomfab_gym.evaluation.policy import EvaluationPlan


# ---------------------------------------------------------------------------
# Canonical paths and concurrency constants
# ---------------------------------------------------------------------------

Y_LAB_DIR = Path(__file__).resolve().parent
HACKATHON_DIR = Y_LAB_DIR.parent
ATOMFAB_DIR = HACKATHON_DIR.parent
REPO_ROOT = ATOMFAB_DIR.parent
CONFIG_PATH = Y_LAB_DIR / "config.json"
SWARM_RUNS_DIR = ATOMFAB_DIR / "runs" / "swarm"
SCHEDULER_LOCK_PATH = SWARM_RUNS_DIR / "scheduler.lock"
JOB_QUEUE_DIR = SWARM_RUNS_DIR / "queue"

MAX_CONCURRENT_WORKERS = 2

WORKER_ENV_VARS: dict[str, str] = {
    "JAX_PLATFORMS": "cpu",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

CUSTOM_MODELS: tuple[str, ...] = ("dose_q", "route_q", "joint_sarsa")
CORE_MODELS: tuple[str, ...] = ("dose_q", "exposure")
REMAINING_MODELS: tuple[str, ...] = ("route_q", "joint_sarsa")

# Expected dev plan digest prefixes documented in SWARM_PLAN.md (NumPy 2.4.6)
EXPECTED_DEV_PLAN_PREFIXES: dict[str, str] = {
    "y": "4c4d931717a1",
    "y-risk": "4113b2926037",
}

REQUIRED_PACKAGES: tuple[str, ...] = (
    "atomfab-gym",
    "numpy",
    "scipy",
    "gymnasium",
    "jax",
    "jax-md",
    "ase",
    "pandas",
    "matplotlib",
    "psutil",
)


# ---------------------------------------------------------------------------
# Model contract & registry
# ---------------------------------------------------------------------------

@runtime_checkable
class AgentProtocol(Protocol):
    """Required interface for all trained y_lab agents.

    Each model module (`dose_q.py`, `route_q.py`, `joint_sarsa.py`) must expose:
        - `train_agent(env, seed, *, steps) -> AgentProtocol`
        - An agent class matching `MODEL_REGISTRY[name].class_name` (or `AGENT_CLASS`)
          supporting:
            - `agent(obs) -> int` (deterministic, legal action only, no extra env steps)
            - `agent.save(path) -> Path | None`
            - `AgentClass.load(path) -> AgentProtocol`
          Optional methods:
            - `agent.reset() -> None`
            - `agent.diagnostics() -> dict[str, Any]` (e.g., fallback counts, table size)
    """

    def __call__(self, obs: Mapping[str, Any]) -> int: ...

    def save(self, path: str | Path) -> Any: ...

    @classmethod
    def load(cls, path: str | Path) -> "AgentProtocol": ...


@dataclass(frozen=True)
class ModelSpec:
    name: str
    module: str
    class_name: str
    checkpoint_filename: str = "checkpoint.json"
    is_custom: bool = True


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "dose_q": ModelSpec(
        name="dose_q",
        module="y_lab.dose_q",
        class_name="DoseQAgent",
        checkpoint_filename="checkpoint.json",
        is_custom=True,
    ),
    "route_q": ModelSpec(
        name="route_q",
        module="y_lab.route_q",
        class_name="RouteQAgent",
        checkpoint_filename="checkpoint.json",
        is_custom=True,
    ),
    "joint_sarsa": ModelSpec(
        name="joint_sarsa",
        module="y_lab.joint_sarsa",
        class_name="JointSarsaAgent",
        checkpoint_filename="checkpoint.json",
        is_custom=True,
    ),
    "exposure": ModelSpec(
        name="exposure",
        module="atomfab_gym.agents.reference",
        class_name="ExposureAgent",
        checkpoint_filename="checkpoint.json",
        is_custom=False,
    ),
}


def ensure_hackathon_on_path() -> None:
    """Ensure `atomfab/hackathon` is importable so `y_lab.*` resolves consistently."""
    hackathon_str = str(HACKATHON_DIR)
    if hackathon_str not in sys.path:
        sys.path.insert(0, hackathon_str)


def resolve_model_module(model_name: str):
    """Import and return the module implementing `model_name`."""
    if model_name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {model_name!r}; expected one of {tuple(MODEL_REGISTRY)}")
    ensure_hackathon_on_path()
    spec = MODEL_REGISTRY[model_name]
    return importlib.import_module(spec.module)


def resolve_agent_class(model_name: str) -> type:
    """Resolve the agent class for `model_name`."""
    spec = MODEL_REGISTRY[model_name]
    mod = resolve_model_module(model_name)
    if hasattr(mod, "AGENT_CLASS"):
        return getattr(mod, "AGENT_CLASS")
    if hasattr(mod, spec.class_name):
        return getattr(mod, spec.class_name)
    raise AttributeError(
        f"Module {spec.module!r} must define {spec.class_name!r} (or AGENT_CLASS)"
    )


def train_model(model_name: str, env: FabricationEnv, seed: int, *, steps: int) -> AgentProtocol:
    """Dispatch training via the unified contract for both custom models and `exposure`."""
    if type(steps) is not int or steps < 1:
        raise ValueError(f"steps must be a positive int, got {steps!r}")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"seed must be a nonnegative int, got {seed!r}")
    if model_name == "exposure":
        cls = resolve_agent_class("exposure")
        return cls.train(env, steps=steps, seed=seed)
    mod = resolve_model_module(model_name)
    if not hasattr(mod, "train_agent") or not callable(mod.train_agent):
        raise AttributeError(f"Module {mod.__name__!r} must define callable train_agent(env, seed, *, steps)")
    return mod.train_agent(env, seed, steps=steps)


def load_agent(model_name: str, checkpoint_path: str | Path) -> AgentProtocol:
    """Load a saved agent checkpoint using the model registry."""
    cls = resolve_agent_class(model_name)
    return cls.load(Path(checkpoint_path))


def get_agent_diagnostics(agent: Any) -> dict[str, Any]:
    """Return optional agent diagnostics as a JSON-serializable dict."""
    diag_fn = getattr(agent, "diagnostics", None)
    if callable(diag_fn):
        data = diag_fn()
        if not isinstance(data, Mapping):
            raise TypeError(f"agent.diagnostics() must return a mapping, got {type(data).__name__}")
        return json.loads(json.dumps(dict(data), allow_nan=False))
    return {}


# ---------------------------------------------------------------------------
# Configuration and environment builders
# ---------------------------------------------------------------------------

def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate `config.json`."""
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return validate_config(cfg)


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate required fields and hackathon constraints in config.json."""
    required_top = ("backend", "targets", "settings", "train", "models", "baselines", "comparators", "dev", "final")
    missing = [k for k in required_top if k not in cfg]
    if missing:
        raise ValueError(f"config.json missing required keys: {missing}")
    if cfg["backend"] != "hybrid":
        raise ValueError(f"Hackathon config must use backend='hybrid', got {cfg['backend']!r}")
    if "y" not in cfg["targets"] or "y-risk" not in cfg["targets"]:
        raise ValueError("config.json must define both 'y' and 'y-risk' targets")
    train_cfg = cfg["train"]
    if type(train_cfg.get("steps")) is not int or train_cfg["steps"] < 1:
        raise ValueError("train.steps must be a positive integer")
    seeds = train_cfg.get("seeds")
    if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("train.seeds must be a non-empty list of distinct integers")
    if type(train_cfg.get("shuffle_seed")) is not int:
        raise ValueError("train.shuffle_seed must be an integer")
    for model_name, rewards in cfg["models"].items():
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model in config.json: {model_name!r}")
        if not isinstance(rewards, list) or not rewards:
            raise ValueError(f"Model {model_name!r} must list at least one reward")
    return cfg


def build_design(target_key: str, cfg: dict[str, Any] | None = None) -> StructureDesign:
    """Build a `StructureDesign` for a target key ('y' or 'y-risk')."""
    cfg = cfg if cfg is not None else load_config()
    if target_key not in cfg["targets"]:
        raise KeyError(f"Unknown target {target_key!r}; expected one of {tuple(cfg['targets'])}")
    spec = cfg["targets"][target_key]
    return StructureDesign(
        name=spec["name"],
        nx=int(spec["nx"]),
        ny=int(spec["ny"]),
        target=tuple(spec["target"]),
        protected=tuple(spec.get("protected", ())),
        sensitive=tuple(spec.get("sensitive", ())),
    )


def build_settings(cfg: dict[str, Any] | None = None) -> RunSettings:
    """Build `RunSettings` from config.json."""
    cfg = cfg if cfg is not None else load_config()
    s = cfg["settings"]
    return RunSettings(
        displacement=int(s["displacement"]),
        actions=int(s["actions"]),
        exposure=int(s["exposure"]),
        scenario=str(s["scenario"]),
    )


def make_env(
    target_key: str,
    *,
    reward_fn: Callable | None = None,
    cfg: dict[str, Any] | None = None,
    render_mode: str | None = None,
) -> FabricationEnv:
    """Construct a hybrid FabricationEnv with manual=False."""
    cfg = cfg if cfg is not None else load_config()
    design = build_design(target_key, cfg)
    settings = build_settings(cfg)
    return FabricationEnv(
        design=design,
        settings=settings,
        manual=False,
        reward_fn=reward_fn,
        backend=cfg["backend"],
        render_mode=render_mode,
    )


def make_evaluation_plan(
    target_key: str,
    *,
    episodes: int,
    cfg: dict[str, Any] | None = None,
) -> EvaluationPlan:
    """Construct an EvaluationPlan with manual=False and backend='hybrid'."""
    cfg = cfg if cfg is not None else load_config()
    design = build_design(target_key, cfg)
    settings = build_settings(cfg)
    return EvaluationPlan(
        structure=design,
        settings=settings,
        episodes=int(episodes),
        manual=False,
        backend=cfg["backend"],
    )


# ---------------------------------------------------------------------------
# Action legality, persistent Si order, and canonical fixed-dose comparators
# ---------------------------------------------------------------------------

def assert_legal_action(obs: Mapping[str, Any], action: Any) -> int:
    """Validate that `action` is an integer in `legal_actions(obs)`."""
    if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
        raise ValueError(f"Action must be an int, got {type(action).__name__}: {action!r}")
    act = int(action)
    legal = legal_actions(obs)
    if act not in legal:
        raise ValueError(f"Illegal action {act}; legal actions are {legal.tolist()}")
    return act


def fixed_dose_action(obs: Mapping[str, Any], base_controller: str, *, dose_cap: int = 2) -> int:
    """Select slot and direction from a base controller, then cap dose at min(dose_cap, budget[1]).

    Implements the exact SWARM_PLAN.md specification for `fixed_two` (base='greedy')
    and `planner_two` (base='planner').
    """
    if base_controller not in ("greedy", "planner"):
        raise ValueError(f"base_controller must be 'greedy' or 'planner', got {base_controller!r}")
    base_act = public_action("custom", obs, obs["action_mask"], None, base_controller)
    slot, direction, _ = decode_action(base_act)
    remaining_exposure = int(obs["budget"][1])
    if remaining_exposure < 1:
        raise ValueError("No remaining exposure budget for a legal beam command")
    dose = min(int(dose_cap), remaining_exposure)
    action = encode_action(slot, direction, dose)
    return assert_legal_action(obs, action)


def fixed_two(obs: Mapping[str, Any]) -> int:
    """Greedy slot & direction with dose = min(2, remaining_exposure)."""
    return fixed_dose_action(obs, "greedy", dose_cap=2)


def planner_two(obs: Mapping[str, Any]) -> int:
    """Risk-weighted planner slot & direction with dose = min(2, remaining_exposure)."""
    return fixed_dose_action(obs, "planner", dose_cap=2)


def make_comparator(name: str) -> Callable[[Mapping[str, Any]], int]:
    """Return a comparator policy callable by name ('fixed_two' or 'planner_two')."""
    if name == "fixed_two":
        return fixed_two
    if name == "planner_two":
        return planner_two
    raise KeyError(f"Unknown comparator {name!r}; expected 'fixed_two' or 'planner_two'")


# ---------------------------------------------------------------------------
# Reload verification & checkpoint hashing
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_agent_reload(
    model_name: str,
    agent: AgentProtocol,
    checkpoint_path: str | Path,
    sample_observations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Reload a saved checkpoint and verify determinism, legality, and exact agreement."""
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {ckpt}")
    if not sample_observations:
        raise ValueError("verify_agent_reload requires at least one sample observation")

    digest = sha256_file(ckpt)
    reloaded = load_agent(model_name, ckpt)

    actions_recorded: list[int] = []
    for idx, obs in enumerate(sample_observations):
        for obj in (agent, reloaded):
            reset_fn = getattr(obj, "reset", None)
            if callable(reset_fn):
                reset_fn()
        a1 = assert_legal_action(obs, agent(obs))
        a2 = assert_legal_action(obs, agent(obs))
        if a1 != a2:
            raise AssertionError(
                f"Original agent {model_name!r} is non-deterministic at obs[{idx}]: {a1} != {a2}"
            )
        r1 = assert_legal_action(obs, reloaded(obs))
        r2 = assert_legal_action(obs, reloaded(obs))
        if r1 != r2:
            raise AssertionError(
                f"Reloaded agent {model_name!r} is non-deterministic at obs[{idx}]: {r1} != {r2}"
            )
        if a1 != r1:
            raise AssertionError(
                f"Reloaded agent {model_name!r} disagrees with original at obs[{idx}]: {r1} != {a1}"
            )
        actions_recorded.append(r1)

    return {
        "checkpoint_sha256": digest,
        "checked_observations": len(sample_observations),
        "actions": actions_recorded,
        "reload_verified": True,
    }


# ---------------------------------------------------------------------------
# Deterministic job planning & shuffling (Core 24 first, then Remaining 36)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainingJob:
    job_id: str
    experiment: str
    target: str
    model: str
    reward: str
    seed: int
    steps: int
    group: str
    order_index: int

    def job_dir(self, base_dir: Path | str = SWARM_RUNS_DIR) -> Path:
        return Path(base_dir) / self.experiment / self.target / self.model / self.reward / str(self.seed)

    def checkpoint_path(self, base_dir: Path | str = SWARM_RUNS_DIR) -> Path:
        spec = MODEL_REGISTRY[self.model]
        return self.job_dir(base_dir) / spec.checkpoint_filename

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deterministic_permutation(
    items: Sequence[tuple[str, str]],
    *,
    shuffle_seed: int,
    group: str,
    target: str,
    seed: int,
) -> list[tuple[str, str]]:
    """Deterministically shuffle `(model, reward)` variants for a `(group, target, seed)` slice."""
    tag = f"{shuffle_seed}:{group}:{target}:{seed}".encode("utf-8")
    derived_seed = int.from_bytes(sha256(tag).digest()[:8], "little")
    rng = np.random.default_rng(derived_seed)
    indices = rng.permutation(len(items))
    return [items[int(i)] for i in indices]


def build_job_plan(
    cfg: dict[str, Any] | None = None,
    *,
    experiment: str = "train",
    group: str = "all",
    targets: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
    rewards: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    steps: int | None = None,
) -> list[TrainingJob]:
    """Generate the deterministic ordered list of training jobs.

    - `group='core'`: `dose_q` x 3 rewards + `exposure` x `shaped` (24 fits for 2 targets x 3 seeds).
    - `group='remaining'`: `route_q` x 3 rewards + `joint_sarsa` x 3 rewards (36 fits).
    - `group='all'`: core 24 first, followed by remaining 36 (60 fits total).
    Within each group, variants for each `(target, seed)` are deterministically shuffled
    using `cfg['train']['shuffle_seed']`.
    """
    cfg = cfg if cfg is not None else load_config()
    if group not in ("all", "core", "remaining"):
        raise ValueError(f"group must be 'all', 'core', or 'remaining', got {group!r}")

    target_list = list(cfg["targets"].keys()) if targets is None else list(targets)
    seed_list = [int(s) for s in (cfg["train"]["seeds"] if seeds is None else seeds)]
    step_count = int(cfg["train"]["steps"] if steps is None else steps)
    shuffle_seed = int(cfg["train"]["shuffle_seed"])
    model_filter = set(models) if models is not None else None
    reward_filter = set(rewards) if rewards is not None else None

    groups_to_run = ("core", "remaining") if group == "all" else (group,)
    group_models = {
        "core": [m for m in CORE_MODELS if m in cfg["models"]],
        "remaining": [m for m in REMAINING_MODELS if m in cfg["models"]],
    }
    # Preserve any extra models added to config.json in remaining
    accounted = set(CORE_MODELS) | set(REMAINING_MODELS)
    for m in cfg["models"]:
        if m not in accounted:
            group_models["remaining"].append(m)

    jobs: list[TrainingJob] = []
    seen_ids: set[str] = set()

    for grp in groups_to_run:
        variants: list[tuple[str, str]] = []
        for m in group_models[grp]:
            for r in cfg["models"][m]:
                variants.append((m, r))

        for tgt in target_list:
            if tgt not in cfg["targets"]:
                raise KeyError(f"Unknown target {tgt!r}")
            for s in seed_list:
                shuffled = _deterministic_permutation(
                    variants,
                    shuffle_seed=shuffle_seed,
                    group=grp,
                    target=tgt,
                    seed=s,
                )
                for m, r in shuffled:
                    if model_filter is not None and m not in model_filter:
                        continue
                    if reward_filter is not None and r not in reward_filter:
                        continue
                    job_id = f"{experiment}/{tgt}/{m}/{r}/{s}"
                    if job_id in seen_ids:
                        raise RuntimeError(f"Duplicate job_id generated: {job_id}")
                    seen_ids.add(job_id)
                    jobs.append(
                        TrainingJob(
                            job_id=job_id,
                            experiment=experiment,
                            target=tgt,
                            model=m,
                            reward=r,
                            seed=s,
                            steps=step_count,
                            group=grp,
                            order_index=len(jobs),
                        )
                    )

    return jobs


# ---------------------------------------------------------------------------
# Provenance & atomic JSON I/O
# ---------------------------------------------------------------------------

def software_versions() -> dict[str, str | None]:
    """Record Python, platform, and key package versions."""
    versions: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    for name in REQUIRED_PACKAGES:
        try:
            versions[name] = pkg_version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def y_lab_code_hash(directory: Path = Y_LAB_DIR) -> str:
    """Compute a deterministic SHA-256 fingerprint over all .py and .json files in y_lab/."""
    h = sha256()
    files = sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix in (".py", ".json") and "__pycache__" not in p.parts
    )
    for path in files:
        rel = path.relative_to(directory).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(path.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def git_code_hash(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Return git HEAD commit, dirty status, and y_lab source tree SHA-256."""
    commit: str | None = None
    dirty: bool | None = None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        dirty = bool(status.strip())
    except Exception:
        pass
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "y_lab_sha256": y_lab_code_hash(),
    }


def collect_provenance() -> dict[str, Any]:
    """Collect full software version and code provenance metadata."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software_versions": software_versions(),
        "code_hash": git_code_hash(),
    }


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """Atomically write JSON (no NaN/Inf) to disk via temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target
