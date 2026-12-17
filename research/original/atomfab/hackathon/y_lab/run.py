"""Bounded single-scheduler runner and job queue for AtomFab Challenge 3.18 (`y_lab`).

Hard resource & concurrency invariants:
- Exclusive `fcntl.flock` lock at `atomfab/runs/swarm/scheduler.lock` prevents
  duplicate scheduler instances.
- Hard ceiling of 2 concurrent computationally intensive workers (`spawn` pool).
- Worker processes run at reduced priority (`os.nice(10)`) with scoped CPU/thread
  environment variables set BEFORE importing NumPy/JAX/AtomFab.
- Adaptive throttling via `y_lab.resources.AdaptiveConcurrencyController` keeps
  combined RSS < 4 GiB, preserves ~25% system CPU headroom, throttles to 1 on
  pressure/swap/contention, pauses on critical pressure, and falls back to 1 if
  monitoring is unreliable.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Mapping, Sequence
import uuid

# Allow direct script execution (`python atomfab/hackathon/y_lab/run.py ...`)
_THIS_DIR = Path(__file__).resolve().parent
_HACKATHON_DIR = _THIS_DIR.parent
if str(_HACKATHON_DIR) not in sys.path:
    sys.path.insert(0, str(_HACKATHON_DIR))

# Belt-and-suspenders: if this module is imported inside a spawned worker process,
# enforce scoped CPU/single-thread env vars BEFORE importing numpy/jax/atomfab_gym.
if mp.current_process().name != "MainProcess":
    for _k, _v in (
        ("JAX_PLATFORMS", "cpu"),
        ("OMP_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
        ("VECLIB_MAXIMUM_THREADS", "1"),
        ("NUMEXPR_NUM_THREADS", "1"),
    ):
        os.environ[_k] = _v

from y_lab.contract import (
    CONFIG_PATH,
    JOB_QUEUE_DIR,
    MAX_CONCURRENT_WORKERS,
    MODEL_REGISTRY,
    SCHEDULER_LOCK_PATH,
    SWARM_RUNS_DIR,
    WORKER_ENV_VARS,
    TrainingJob,
    assert_legal_action,
    build_design,
    build_job_plan,
    build_settings,
    collect_provenance,
    get_agent_diagnostics,
    load_agent,
    load_config,
    make_env,
    make_evaluation_plan,
    sha256_file,
    train_model,
    verify_agent_reload,
    write_json_atomic,
)
from y_lab.resources import (
    AdaptiveConcurrencyController,
    ConcurrencyDecision,
    probe_worker_rss_mib,
    sample_resources,
)


EXCLUDED_FINAL_SEEDS: frozenset[int] = frozenset({
    17, 29, 41,          # pilot training seeds
    71, 72,              # smoke test train & eval seeds
    101, 211, 307,       # experiment training seeds
    9182,                # shuffle seed
    845319,              # starter notebook eval seed
    2601215,             # pilot eval seed
    3615101,             # dev eval seed
})

WORKER_NICE_INCREMENT = 10


# ---------------------------------------------------------------------------
# Exclusive scheduler lock (`fcntl.flock`)
# ---------------------------------------------------------------------------

class SchedulerLockError(RuntimeError):
    """Raised when another scheduler instance already holds the exclusive lock."""


class SchedulerLock:
    """Non-blocking exclusive file lock preventing duplicate heavy schedulers."""

    def __init__(self, lock_path: str | Path = SCHEDULER_LOCK_PATH, *, purpose: str = "scheduler") -> None:
        self.lock_path = Path(lock_path)
        self.purpose = purpose
        self._fd: int | None = None

    def acquire(self) -> "SchedulerLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            holder = ""
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                holder = os.read(fd, 1024).decode("utf-8", errors="replace").strip()
            except OSError:
                pass
            os.close(fd)
            detail = f" (held by: {holder})" if holder else ""
            raise SchedulerLockError(
                f"Scheduler lock already active at {self.lock_path}{detail}. "
                "Only one @runner scheduler may run computationally intensive jobs at a time."
            ) from exc

        self._fd = fd
        payload = json.dumps({
            "pid": os.getpid(),
            "purpose": self.purpose,
            "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (payload + "\n").encode("utf-8"))
        os.fsync(fd)
        return self

    def release(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    def __enter__(self) -> "SchedulerLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


# ---------------------------------------------------------------------------
# Worker initialization and persistent spawn pool (max 2 workers)
# ---------------------------------------------------------------------------

_WORKER_NICE_APPLIED: int | None = None
_WORKER_NICE_ERROR: str | None = None


def _worker_init() -> None:
    """Initializer executed inside each spawned worker BEFORE heavy imports."""
    global _WORKER_NICE_APPLIED, _WORKER_NICE_ERROR

    # Apply scoped single-thread / CPU JAX env vars inside worker process ONLY
    for key, val in WORKER_ENV_VARS.items():
        os.environ[key] = val

    # Reduce worker priority (`nice -n 10` equivalent)
    try:
        current = os.nice(0)
        if current < WORKER_NICE_INCREMENT:
            _WORKER_NICE_APPLIED = os.nice(WORKER_NICE_INCREMENT - current)
        else:
            _WORKER_NICE_APPLIED = current
        _WORKER_NICE_ERROR = None
    except OSError as exc:
        _WORKER_NICE_APPLIED = None
        _WORKER_NICE_ERROR = f"{type(exc).__name__}: {exc}"

    if str(_HACKATHON_DIR) not in sys.path:
        sys.path.insert(0, str(_HACKATHON_DIR))


def _worker_identity(hold_s: float = 0.0) -> dict[str, Any]:
    """Lightweight probe returning worker PID, niceness, and scoped env vars."""
    if hold_s > 0.0:
        time.sleep(hold_s)
    nice_val: int | None
    try:
        nice_val = os.nice(0)
    except OSError:
        nice_val = _WORKER_NICE_APPLIED
    return {
        "pid": os.getpid(),
        "nice": nice_val,
        "nice_requested": WORKER_NICE_INCREMENT,
        "nice_applied": nice_val is not None and nice_val >= WORKER_NICE_INCREMENT,
        "nice_error": _WORKER_NICE_ERROR,
        "env": {k: os.environ.get(k) for k in WORKER_ENV_VARS},
    }


class BoundedWorkerPool:
    """Persistent `spawn` multiprocessing pool hard-capped at MAX_CONCURRENT_WORKERS (2)."""

    def __init__(self, max_workers: int = MAX_CONCURRENT_WORKERS) -> None:
        if type(max_workers) is not int or not (1 <= max_workers <= MAX_CONCURRENT_WORKERS):
            raise ValueError(
                f"Pool workers must be an int in [1, {MAX_CONCURRENT_WORKERS}], got {max_workers!r}"
            )
        self._max_workers = max_workers
        self._ctx = mp.get_context("spawn")
        self._executor: ProcessPoolExecutor | None = None
        self._worker_pids: set[int] = set()
        self._start_pool(max_workers)

    def _start_pool(self, size: int) -> None:
        # Temporarily inject scoped WORKER_ENV_VARS strictly while spawning workers so
        # spawned children inherit all 6 vars BEFORE Python imports numpy/jax/atomfab_gym,
        # then restore the parent process environment identically in `finally`.
        sentinel = object()
        saved_env = {k: os.environ.get(k, sentinel) for k in WORKER_ENV_VARS}
        try:
            for k, v in WORKER_ENV_VARS.items():
                os.environ[k] = v
            self._executor = ProcessPoolExecutor(
                max_workers=size,
                mp_context=self._ctx,
                initializer=_worker_init,
            )
            self._max_workers = size
            self._worker_pids = set()
            # Force all `size` workers to spawn while scoped env vars are active,
            # and discover their PIDs immediately for accurate RSS monitoring.
            hold_s = 0.05 if size > 1 else 0.0
            futs = [self._executor.submit(_worker_identity, hold_s) for _ in range(size)]
            for fut in futs:
                info = fut.result(timeout=30)
                self._worker_pids.add(int(info["pid"]))
        finally:
            for k, old in saved_env.items():
                if old is sentinel:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = str(old)

    @property
    def max_workers(self) -> int:
        return self._max_workers

    @property
    def worker_pids(self) -> list[int]:
        pids = set(self._worker_pids)
        if self._executor is not None:
            procs = getattr(self._executor, "_processes", None)
            if isinstance(procs, Mapping):
                pids.update(int(p) for p in procs.keys())
        return sorted(pids)

    def submit(self, fn: Callable, *args: Any, **kwargs: Any) -> Future:
        if self._executor is None:
            raise RuntimeError("BoundedWorkerPool is closed")
        return self._executor.submit(fn, *args, **kwargs)

    def shrink_to_one(self) -> None:
        """Recreate pool with 1 worker when idle to release RSS back to macOS."""
        if self._max_workers <= 1:
            return
        self.close()
        self._start_pool(1)

    def ensure_capacity(self, desired_workers: int) -> None:
        """Grow back up to requested capacity (never above MAX_CONCURRENT_WORKERS)."""
        desired = max(1, min(int(desired_workers), MAX_CONCURRENT_WORKERS))
        if desired > self._max_workers:
            self.close()
            self._start_pool(desired)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None
            self._worker_pids = set()

    def __enter__(self) -> "BoundedWorkerPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Worker-side job execution helpers (must be top-level for `spawn` pickling)
# ---------------------------------------------------------------------------

def _append_log(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"[{ts}] {message}\n")


def _validate_finite_reward(value: Any) -> None:
    if isinstance(value, Mapping):
        if not value:
            raise ValueError("Reward callback returned empty mapping")
        for k, v in value.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite reward term {k!r}: {v!r}")
    else:
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite scalar reward: {value!r}")


def _copy_obs(obs: Mapping[str, Any]) -> dict[str, Any]:
    import numpy as np
    return {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in obs.items()}


def _execute_training_job_worker(
    job_dict: dict[str, Any],
    cfg: dict[str, Any],
    base_dir_str: str,
    attempt: int,
) -> dict[str, Any]:
    """Execute one complete training fit, reload-verify checkpoint, and save artifacts."""
    from atomfab_gym import legal_actions, silicon_sites
    from y_lab.rewards import get_reward_fn

    job = TrainingJob(**job_dict)
    base_dir = Path(base_dir_str)
    job_dir = job.job_dir(base_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    log_path = job_dir / "run.log"
    ckpt_path = job.checkpoint_path(base_dir)
    result_path = job_dir / "result.json"

    ident = _worker_identity()
    provenance = collect_provenance()
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    job_config_doc = {
        "job": job.to_dict(),
        "backend": cfg["backend"],
        "target_spec": cfg["targets"][job.target],
        "settings": cfg["settings"],
        "attempt": attempt,
        "worker": ident,
        "provenance": provenance,
    }
    write_json_atomic(job_dir / "config.json", job_config_doc)
    _append_log(
        log_path,
        f"START attempt={attempt} job={job.job_id} steps={job.steps} "
        f"pid={ident['pid']} nice={ident['nice']} env={ident['env']}",
    )

    try:
        base_reward_fn = get_reward_fn(job.reward)

        actual_steps = 0
        md_verified_swaps = 0
        episodes_completed = 0
        seen_states: set[tuple[int, ...]] = set()
        sample_obs: list[dict[str, Any]] = []
        captured_budget1 = False

        def tracked_reward(t):
            nonlocal actual_steps, md_verified_swaps, episodes_completed, captured_budget1
            if t.info.get("backend") != "hybrid":
                raise RuntimeError(f"Expected hybrid backend, got {t.info.get('backend')!r}")
            actual_steps += 1
            if float(t.info.get("relaxation_fs", 0.0)) > 0.0:
                md_verified_swaps += 1
            if t.terminated or t.truncated:
                episodes_completed += 1
            seen_states.add(tuple(int(x) for x in silicon_sites(t.previous)))

            # Collect diverse sample observations for reload determinism verification
            if len(sample_obs) < 6 and len(legal_actions(t.previous)) > 0:
                sample_obs.append(_copy_obs(t.previous))
            elif (
                not captured_budget1
                and int(t.previous["budget"][1]) == 1
                and len(legal_actions(t.previous)) > 0
            ):
                sample_obs.append(_copy_obs(t.previous))
                captured_budget1 = True

            out = base_reward_fn(t)
            _validate_finite_reward(out)
            return out

        with make_env(job.target, reward_fn=tracked_reward, cfg=cfg) as env:
            agent = train_model(job.model, env, job.seed, steps=job.steps)

        if actual_steps != job.steps:
            raise RuntimeError(
                f"Step count mismatch for {job.job_id}: actual_steps={actual_steps}, expected={job.steps}"
            )
        if job.steps >= 32 and md_verified_swaps <= 0:
            raise RuntimeError(
                f"Zero MD-verified swaps in hybrid training for {job.job_id} over {actual_steps} steps"
            )

        # Ensure we always have deterministic probe observations for reload verification
        if len(sample_obs) < 3:
            with make_env(job.target, cfg=cfg) as probe_env:
                for probe_seed in (job.seed + 10000, job.seed + 20000, job.seed + 30000):
                    pobs, _ = probe_env.reset(seed=probe_seed)
                    if len(legal_actions(pobs)) > 0:
                        sample_obs.append(_copy_obs(pobs))

        agent.save(ckpt_path)
        reload_check = verify_agent_reload(job.model, agent, ckpt_path, sample_obs)
        diagnostics = get_agent_diagnostics(agent)

        runtime_s = time.perf_counter() - t0
        rss_mib, _ = probe_worker_rss_mib([ident["pid"]])

        result_doc = {
            "status": "complete",
            "job_id": job.job_id,
            "experiment": job.experiment,
            "target": job.target,
            "model": job.model,
            "reward": job.reward,
            "seed": job.seed,
            "group": job.group,
            "backend": cfg["backend"],
            "requested_steps": job.steps,
            "actual_steps": actual_steps,
            "md_verified_swaps": md_verified_swaps,
            "episodes_completed": episodes_completed,
            "unique_training_states": len(seen_states),
            "runtime_s": round(runtime_s, 4),
            "checkpoint_path": ckpt_path.name,
            "checkpoint_sha256": reload_check["checkpoint_sha256"],
            "reload_verified": True,
            "reload_check": reload_check,
            "agent_diagnostics": diagnostics,
            "worker_pid": ident["pid"],
            "worker_nice": ident["nice"],
            "worker_rss_mib": round(rss_mib, 2),
            "worker_env": ident["env"],
            "attempt": attempt,
            "started_at_utc": started_utc,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "software_versions": provenance["software_versions"],
            "code_hash": provenance["code_hash"],
        }
        write_json_atomic(result_path, result_doc)
        _append_log(
            log_path,
            f"COMPLETE attempt={attempt} steps={actual_steps} md_swaps={md_verified_swaps} "
            f"runtime={runtime_s:.2f}s rss={rss_mib:.1f}MiB sha256={reload_check['checkpoint_sha256'][:12]}",
        )
        return result_doc

    except Exception as exc:
        runtime_s = time.perf_counter() - t0
        tb = traceback.format_exc()
        err_doc = {
            "status": "failed",
            "job_id": job.job_id,
            "experiment": job.experiment,
            "target": job.target,
            "model": job.model,
            "reward": job.reward,
            "seed": job.seed,
            "group": job.group,
            "backend": cfg["backend"],
            "requested_steps": job.steps,
            "runtime_s": round(runtime_s, 4),
            "attempt": attempt,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": tb,
            "worker_pid": ident["pid"],
            "worker_nice": ident["nice"],
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "software_versions": provenance["software_versions"],
            "code_hash": provenance["code_hash"],
        }
        write_json_atomic(job_dir / f"attempt_{attempt}_error.json", err_doc)
        _append_log(log_path, f"FAILED attempt={attempt} {type(exc).__name__}: {exc}\n{tb}")
        return err_doc


def _execute_smoke_eval_worker(
    target_key: str,
    model_name: str,
    checkpoint_path_str: str,
    eval_seed: int,
    episodes: int,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Verify a trained smoke checkpoint on hybrid evaluation and exact replay."""
    from atomfab_gym.evaluation.policy import evaluate

    agent1 = load_agent(model_name, checkpoint_path_str)
    agent2 = load_agent(model_name, checkpoint_path_str)
    plan = make_evaluation_plan(target_key, episodes=episodes, cfg=cfg)
    rep1 = evaluate(plan, agent1, seed=eval_seed, agent_description=f"{model_name} smoke pass 1")
    rep2 = evaluate(plan, agent2, seed=eval_seed, agent_description=f"{model_name} smoke pass 2")

    frames_match = True
    all_valid = True
    for ep1, ep2 in zip(rep1["runs"]["policy"], rep2["runs"]["policy"], strict=True):
        if not ep1["metrics"]["valid"] or not ep2["metrics"]["valid"]:
            all_valid = False
        if ep1["episode_seed"] != ep2["episode_seed"] or ep1["frames"] != ep2["frames"]:
            frames_match = False

    return {
        "model": model_name,
        "target": target_key,
        "eval_seed": eval_seed,
        "episodes": episodes,
        "declaration_sha256": rep1["declaration_sha256"],
        "all_valid": all_valid,
        "reload_frames_match": frames_match,
        "summary": rep1["summaries"]["policy"],
        "episode_frames_sha256": _hash_json([ep["frames"] for ep in rep1["runs"]["policy"]]),
    }


def _execute_eval_bundle_worker(
    target_key: str,
    train_seed: int,
    split: str,
    eval_seed: int,
    episodes: int,
    checkpoint_map: dict[str, dict[str, Any]],
    output_dir_str: str,
    cfg: dict[str, Any],
    selection_path_str: str | None = None,
    primary_name: str | None = None,
) -> dict[str, Any]:
    """Run paired hybrid evaluation for one `(target, train_seed)` via `y_lab.evaluate`."""
    from y_lab import evaluate as eval_mod

    out_dir = Path(output_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if hasattr(eval_mod, "evaluate_target_seed_bundle"):
        manifest = {
            label: {
                "model": info["model"],
                "reward": info.get("reward"),
                "seed": train_seed,
                "checkpoint": info["checkpoint_path"],
                "checkpoint_sha256": info.get("checkpoint_sha256"),
            }
            for label, info in checkpoint_map.items()
        }
        policies, ckpt_meta = eval_mod.load_candidate_policies_from_manifest(manifest)
        raw = eval_mod.evaluate_target_seed_bundle(
            target_key,
            policies,
            phase=split,
            train_seed=train_seed,
            eval_seed=eval_seed,
            episodes=episodes,
            primary_name=primary_name,
            include_controls=True,
            selection_record=selection_path_str if split == "final" else None,
            cfg=cfg,
            training_metadata={"checkpoints": ckpt_meta},
            output_dir=out_dir,
            export_html=True,
        )
        report = {
            "report_path": str(out_dir / "report.json"),
            "summary_path": str(out_dir / "summary.json"),
            "declaration_sha256": raw["declaration_sha256"],
            "evaluation_seed": raw["evaluation_seed"],
            "primary_policy_name": raw.get("primary_policy_name"),
            "policy_aliases": raw.get("policy_aliases"),
            "summaries": raw["summaries"],
        }
    else:
        from atomfab_gym.evaluation.policy import evaluate as af_evaluate
        from y_lab.contract import make_comparator

        plan = make_evaluation_plan(target_key, episodes=episodes, cfg=cfg)
        loaded_policies: dict[str, Any] = {}
        for label, info in checkpoint_map.items():
            loaded_policies[label] = load_agent(info["model"], info["checkpoint_path"])
        for comp in cfg["comparators"]:
            loaded_policies[comp] = make_comparator(comp)

        items = list(loaded_policies.items())
        primary_name, primary_fn = items[0]
        comparators = dict(items[1:])
        raw = af_evaluate(
            plan,
            primary_fn,
            seed=eval_seed,
            baselines=tuple(cfg["baselines"]),
            comparators=comparators,
            agent_description=f"{split} evaluation ({target_key}, seed={train_seed}, primary={primary_name})",
            training={"split": split, "target": target_key, "train_seed": train_seed, "primary_alias": primary_name},
        )
        raw["primary_policy_name"] = primary_name
        write_json_atomic(out_dir / "report.json", raw)
        report = {
            "report_path": str(out_dir / "report.json"),
            "declaration_sha256": raw["declaration_sha256"],
            "evaluation_seed": raw["evaluation_seed"],
            "summaries": raw["summaries"],
        }

    return {
        "status": "complete",
        "target": target_key,
        "train_seed": train_seed,
        "split": split,
        "eval_seed": eval_seed,
        "episodes": episodes,
        "runtime_s": round(time.perf_counter() - t0, 4),
        "output_dir": str(out_dir),
        "report": report,
    }


def _hash_json(obj: Any) -> str:
    from y_lab.contract import sha256_bytes
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


# ---------------------------------------------------------------------------
# Resume verification
# ---------------------------------------------------------------------------

def is_job_complete(
    job: TrainingJob,
    base_dir: Path | str = SWARM_RUNS_DIR,
    *,
    expected_backend: str = "hybrid",
) -> tuple[bool, str, dict[str, Any] | None]:
    """Return `(True, 'ok', result_doc)` ONLY if job is complete and checkpoint SHA-256 matches."""
    job_dir = job.job_dir(base_dir)
    result_path = job_dir / "result.json"
    if not result_path.is_file():
        return False, "missing_result_json", None

    try:
        doc = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"corrupt_result_json:{exc}", None

    if doc.get("status") != "complete":
        return False, f"status={doc.get('status')!r}", doc
    if doc.get("reload_verified") is not True:
        return False, "reload_not_verified", doc

    expected_fields = {
        "job_id": job.job_id,
        "target": job.target,
        "model": job.model,
        "reward": job.reward,
        "seed": job.seed,
        "requested_steps": job.steps,
        "actual_steps": job.steps,
        "backend": expected_backend,
    }
    for k, expected in expected_fields.items():
        if doc.get(k) != expected:
            return False, f"mismatch_{k}:got={doc.get(k)!r},expected={expected!r}", doc

    ckpt_rel = doc.get("checkpoint_path")
    expected_sha = doc.get("checkpoint_sha256")
    if not ckpt_rel or not expected_sha:
        return False, "missing_checkpoint_metadata", doc

    ckpt_path = job_dir / ckpt_rel
    if not ckpt_path.is_file():
        return False, "missing_checkpoint_file", doc

    actual_sha = sha256_file(ckpt_path)
    if actual_sha != expected_sha:
        return False, f"checkpoint_sha256_mismatch:got={actual_sha[:12]},expected={expected_sha[:12]}", doc

    return True, "ok", doc


# ---------------------------------------------------------------------------
# Adaptive scheduler for training batches
# ---------------------------------------------------------------------------

def run_training_jobs(
    jobs: Sequence[TrainingJob],
    cfg: dict[str, Any] | None = None,
    *,
    base_dir: Path | str = SWARM_RUNS_DIR,
    max_workers: int = MAX_CONCURRENT_WORKERS,
    resume: bool = True,
    acquire_lock: bool = True,
    lock_path: Path | str = SCHEDULER_LOCK_PATH,
    controller: AdaptiveConcurrencyController | None = None,
    worker_fn: Callable[[dict[str, Any], dict[str, Any], str, int], dict[str, Any]] = _execute_training_job_worker,
    pause_poll_s: float = 2.0,
    max_pause_polls: int = 300,
) -> dict[str, Any]:
    """Execute training jobs through the single bounded scheduler with adaptive throttling & single sequential retry."""
    cfg = cfg if cfg is not None else load_config()
    if type(max_workers) is not int or not (1 <= max_workers <= MAX_CONCURRENT_WORKERS):
        raise ValueError(f"max_workers must be 1 or {MAX_CONCURRENT_WORKERS}, got {max_workers!r}")

    base_path = Path(base_dir)
    base_path.mkdir(parents=True, exist_ok=True)
    ctrl = controller or AdaptiveConcurrencyController(max_workers=max_workers)

    def _run_body() -> dict[str, Any]:
        t_batch = time.perf_counter()
        skipped: list[dict[str, Any]] = []
        pending: list[TrainingJob] = []

        for job in jobs:
            if resume:
                ok, reason, doc = is_job_complete(job, base_path, expected_backend=cfg["backend"])
                if ok and doc is not None:
                    skipped.append({"job_id": job.job_id, "checkpoint_sha256": doc["checkpoint_sha256"]})
                    continue
            pending.append(job)

        completed: list[dict[str, Any]] = []
        first_attempt_failed: list[tuple[TrainingJob, dict[str, Any]]] = []
        repeat_failed: list[dict[str, Any]] = []
        throttle_events: list[dict[str, Any]] = []
        peak_worker_rss_mib = 0.0

        def _record_decision(dec: ConcurrencyDecision) -> None:
            nonlocal peak_worker_rss_mib
            peak_worker_rss_mib = max(peak_worker_rss_mib, dec.snapshot.worker_rss_mib)
            if dec.action != "run_two":
                throttle_events.append({
                    "timestamp": dec.snapshot.timestamp,
                    "action": dec.action,
                    "target_workers": dec.target_workers,
                    "reasons": list(dec.reasons),
                    "worker_rss_mib": round(dec.snapshot.worker_rss_mib, 2),
                    "cpu_percent": dec.snapshot.cpu_percent,
                    "mem_available_mib": dec.snapshot.mem_available_mib,
                })

        if pending:
            queue = list(pending)
            in_flight: dict[Future, TrainingJob] = {}

            with BoundedWorkerPool(max_workers=max_workers) as pool:
                while queue or in_flight:
                    # Wait for at least one in-flight job if queue is empty
                    if not queue:
                        done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                        for fut in done_futs:
                            job = in_flight.pop(fut)
                            res = _collect_future_result(fut, job, base_path, attempt=1)
                            if res.get("status") == "complete":
                                completed.append(res)
                            else:
                                first_attempt_failed.append((job, res))
                        continue

                    # Check adaptive resource limits before dispatching
                    decision = ctrl.decide(pool.worker_pids)
                    _record_decision(decision)
                    allowed = min(max_workers, decision.target_workers)

                    # Reclaim second worker RSS if idle and memory-throttled
                    if decision.reclaim_idle_worker and not in_flight and pool.max_workers > 1:
                        pool.shrink_to_one()

                    if allowed == 0:
                        # Critical memory pressure: drain active work or pause before dispatching
                        if in_flight:
                            done_futs, _ = wait(in_flight.keys(), timeout=pause_poll_s, return_when=FIRST_COMPLETED)
                            for fut in done_futs:
                                job = in_flight.pop(fut)
                                res = _collect_future_result(fut, job, base_path, attempt=1)
                                if res.get("status") == "complete":
                                    completed.append(res)
                                else:
                                    first_attempt_failed.append((job, res))
                        else:
                            paused_ok = False
                            for _ in range(max_pause_polls):
                                time.sleep(pause_poll_s)
                                decision = ctrl.decide(pool.worker_pids)
                                _record_decision(decision)
                                if decision.target_workers > 0:
                                    paused_ok = True
                                    break
                            if not paused_ok:
                                raise RuntimeError(
                                    "Aborted batch after sustained critical memory pressure during pause"
                                )
                        continue

                    # Grow pool back up if stability restored and we previously shrank
                    if allowed > pool.max_workers and not in_flight:
                        pool.ensure_capacity(allowed)

                    while queue and len(in_flight) < min(allowed, pool.max_workers):
                        next_job = queue.pop(0)
                        fut = pool.submit(worker_fn, next_job.to_dict(), cfg, str(base_path), 1)
                        in_flight[fut] = next_job

                    if in_flight:
                        done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                        for fut in done_futs:
                            job = in_flight.pop(fut)
                            res = _collect_future_result(fut, job, base_path, attempt=1)
                            if res.get("status") == "complete":
                                completed.append(res)
                            else:
                                first_attempt_failed.append((job, res))

            # Sequential single retry for any failed jobs in an isolated 1-worker attempt
            if first_attempt_failed:
                with BoundedWorkerPool(max_workers=1) as retry_pool:
                    for job, first_err in first_attempt_failed:
                        dec = ctrl.decide(retry_pool.worker_pids)
                        _record_decision(dec)
                        fut = retry_pool.submit(worker_fn, job.to_dict(), cfg, str(base_path), 2)
                        res2 = _collect_future_result(fut, job, base_path, attempt=2)
                        if res2.get("status") == "complete":
                            completed.append(res2)
                        else:
                            res2["isolated_failure"] = True
                            res2["attempt_1_error"] = first_err.get("error")
                            write_json_atomic(job.job_dir(base_path) / "result.json", res2)
                            repeat_failed.append(res2)

        wall_s = time.perf_counter() - t_batch
        executed_count = len(completed) + len(repeat_failed)
        jobs_per_min = (len(completed) / wall_s * 60.0) if wall_s > 0 and len(completed) > 0 else 0.0

        summary = {
            "experiment": jobs[0].experiment if jobs else "empty",
            "requested_jobs": len(jobs),
            "skipped_complete": len(skipped),
            "executed": executed_count,
            "completed": len(completed),
            "retried_once": len(first_attempt_failed),
            "repeat_failed": len(repeat_failed),
            "max_workers_requested": max_workers,
            "wall_s": round(wall_s, 4),
            "jobs_per_min": round(jobs_per_min, 3),
            "peak_worker_rss_mib": round(peak_worker_rss_mib, 2),
            "throttle_event_count": len(throttle_events),
            "throttle_events_sample": throttle_events[:25],
            "failed_jobs": [
                {"job_id": f["job_id"], "error": f.get("error"), "attempt": f.get("attempt")}
                for f in repeat_failed
            ],
            "completed_job_ids": [c["job_id"] for c in completed],
            "skipped_job_ids": [s["job_id"] for s in skipped],
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": collect_provenance(),
        }
        if jobs:
            exp_dir = base_path / jobs[0].experiment
            exp_dir.mkdir(parents=True, exist_ok=True)
            write_json_atomic(exp_dir / "latest_summary.json", summary)
        return summary

    if acquire_lock:
        with SchedulerLock(lock_path, purpose=f"train:{jobs[0].experiment if jobs else 'empty'}"):
            return _run_body()
    return _run_body()


def _collect_future_result(fut: Future, job: TrainingJob, base_path: Path, *, attempt: int) -> dict[str, Any]:
    try:
        return fut.result()
    except Exception as exc:
        err_doc = {
            "status": "failed",
            "job_id": job.job_id,
            "experiment": job.experiment,
            "target": job.target,
            "model": job.model,
            "reward": job.reward,
            "seed": job.seed,
            "group": job.group,
            "requested_steps": job.steps,
            "attempt": attempt,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json_atomic(job.job_dir(base_path) / f"attempt_{attempt}_error.json", err_doc)
        return err_doc


# ---------------------------------------------------------------------------
# Smoke test & 1-vs-2 worker benchmark
# ---------------------------------------------------------------------------

def run_smoke(
    *,
    models: Sequence[str] | None = None,
    reward: str = "shaped",
    steps: int = 128,
    episodes: int = 4,
    train_seed: int = 71,
    eval_seed: int = 72,
    experiment: str = "smoke",
    max_workers: int = MAX_CONCURRENT_WORKERS,
    resume: bool = False,
    base_dir: Path | str = SWARM_RUNS_DIR,
    lock_path: Path | str = SCHEDULER_LOCK_PATH,
) -> dict[str, Any]:
    """Run SWARM_PLAN.md smoke test (128 steps, 4 episodes on `y`, seeds 71/72)."""
    cfg = load_config()
    selected_models = list(models) if models is not None else list(cfg["models"].keys())
    jobs = build_job_plan(
        cfg,
        experiment=experiment,
        group="all",
        targets=["y"],
        models=selected_models,
        rewards=[reward],
        seeds=[train_seed],
        steps=steps,
    )
    if not jobs:
        raise ValueError(f"No smoke jobs matched models={selected_models}, reward={reward}")

    base_path = Path(base_dir)
    with SchedulerLock(lock_path, purpose=f"smoke:{experiment}"):
        train_summary = run_training_jobs(
            jobs,
            cfg,
            base_dir=base_path,
            max_workers=max_workers,
            resume=resume,
            acquire_lock=False,
        )
        eval_checks: list[dict[str, Any]] = []
        if train_summary["repeat_failed"] == 0:
            with BoundedWorkerPool(max_workers=min(max_workers, len(jobs))) as pool:
                futs = []
                for job in jobs:
                    ckpt = job.checkpoint_path(base_path)
                    futs.append(
                        pool.submit(
                            _execute_smoke_eval_worker,
                            "y",
                            job.model,
                            str(ckpt),
                            eval_seed,
                            episodes,
                            cfg,
                        )
                    )
                for fut in futs:
                    eval_checks.append(fut.result())

    all_passed = (
        train_summary["repeat_failed"] == 0
        and len(eval_checks) == len(jobs)
        and all(c["all_valid"] and c["reload_frames_match"] for c in eval_checks)
    )
    report = {
        "experiment": experiment,
        "all_passed": all_passed,
        "train_summary": train_summary,
        "eval_checks": eval_checks,
        "provenance": collect_provenance(),
    }
    write_json_atomic(base_path / experiment / "smoke_report.json", report)
    return report


def run_benchmark(
    *,
    models: Sequence[str] | None = None,
    reward: str = "shaped",
    steps: int = 128,
    episodes: int = 4,
    train_seed: int = 71,
    eval_seed: int = 72,
    base_dir: Path | str = SWARM_RUNS_DIR,
    lock_path: Path | str = SCHEDULER_LOCK_PATH,
) -> dict[str, Any]:
    """Benchmark the exact same smoke job list with 1 worker vs 2 workers in separate dirs."""
    cfg = load_config()
    selected_models = list(models) if models is not None else list(cfg["models"].keys())
    base_path = Path(base_dir)

    seq_jobs = build_job_plan(
        cfg, experiment="benchmark_seq", group="all",
        targets=["y"], models=selected_models, rewards=[reward], seeds=[train_seed], steps=steps,
    )
    par_jobs = build_job_plan(
        cfg, experiment="benchmark_par", group="all",
        targets=["y"], models=selected_models, rewards=[reward], seeds=[train_seed], steps=steps,
    )

    with SchedulerLock(lock_path, purpose="benchmark:1_vs_2"):
        seq_train = run_training_jobs(
            seq_jobs, cfg, base_dir=base_path, max_workers=1, resume=False, acquire_lock=False
        )
        par_train = run_training_jobs(
            par_jobs, cfg, base_dir=base_path, max_workers=2, resume=False, acquire_lock=False
        )

        # Verify identical checkpoints and identical 4-episode hybrid frames
        comparisons: list[dict[str, Any]] = []
        with BoundedWorkerPool(max_workers=1) as pool:
            for sj, pj in zip(seq_jobs, par_jobs, strict=True):
                s_ckpt = sj.checkpoint_path(base_path)
                p_ckpt = pj.checkpoint_path(base_path)
                s_sha = sha256_file(s_ckpt) if s_ckpt.is_file() else None
                p_sha = sha256_file(p_ckpt) if p_ckpt.is_file() else None
                s_eval = pool.submit(
                    _execute_smoke_eval_worker, "y", sj.model, str(s_ckpt), eval_seed, episodes, cfg
                ).result() if s_sha else None
                p_eval = pool.submit(
                    _execute_smoke_eval_worker, "y", pj.model, str(p_ckpt), eval_seed, episodes, cfg
                ).result() if p_sha else None

                comparisons.append({
                    "model": sj.model,
                    "seq_sha256": s_sha,
                    "par_sha256": p_sha,
                    "checkpoints_identical": s_sha is not None and s_sha == p_sha,
                    "frames_identical": (
                        s_eval is not None
                        and p_eval is not None
                        and s_eval["episode_frames_sha256"] == p_eval["episode_frames_sha256"]
                        and s_eval["reload_frames_match"]
                        and p_eval["reload_frames_match"]
                    ),
                })

    rss_ok = par_train["peak_worker_rss_mib"] < 4096.0
    all_identical = all(c["checkpoints_identical"] and c["frames_identical"] for c in comparisons)
    faster = par_train["jobs_per_min"] > seq_train["jobs_per_min"]
    parallel_recommended = bool(
        seq_train["repeat_failed"] == 0
        and par_train["repeat_failed"] == 0
        and all_identical
        and rss_ok
        and faster
    )

    report = {
        "models": selected_models,
        "steps": steps,
        "episodes": episodes,
        "sequential": seq_train,
        "parallel": par_train,
        "comparisons": comparisons,
        "checks": {
            "all_identical_decisions_and_checkpoints": all_identical,
            "parallel_peak_rss_under_4gib": rss_ok,
            "parallel_faster_jobs_per_min": faster,
        },
        "parallel_recommended": parallel_recommended,
        "recommended_workers": 2 if parallel_recommended else 1,
        "provenance": collect_provenance(),
    }
    write_json_atomic(base_path / "benchmark_report.json", report)
    return report


# ---------------------------------------------------------------------------
# Evaluation runner (with strict final-seed lock)
# ---------------------------------------------------------------------------

def _load_unlocked_final_selection(selection_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Enforce Phase 3 lock: final evaluation requires frozen selection with unlocked seed."""
    cfg_seed = cfg["final"].get("seed")
    if not selection_path.is_file():
        raise RuntimeError(
            f"Final evaluation is LOCKED: missing frozen selection record at {selection_path}. "
            "Select the policy on dev data and run `save-selection` before unlocking final evaluation."
        )
    sel = json.loads(selection_path.read_text(encoding="utf-8"))
    final_seed = sel.get("final_seed")
    if final_seed is None:
        raise RuntimeError("Final evaluation is LOCKED: selection.json has final_seed=null.")
    if not sel.get("verified_against_dev_table", False):
        raise RuntimeError(
            "Final evaluation is LOCKED: selection.json must set verified_against_dev_table=true "
            "after @verifier checks the dev selection."
        )
    if type(final_seed) is not int or final_seed < 0:
        raise ValueError(f"Invalid final_seed in selection.json: {final_seed!r}")
    if final_seed in EXCLUDED_FINAL_SEEDS:
        raise ValueError(f"final_seed {final_seed} collides with reserved pilot/train/smoke/dev seeds!")
    if cfg_seed is not None and cfg_seed != final_seed:
        raise ValueError(f"config.json final.seed ({cfg_seed}) != selection.json final_seed ({final_seed})")

    selected_model = sel.get("selected_model") or (
        sel.get("selected", {}).get("model") if isinstance(sel.get("selected"), Mapping) else None
    )
    selected_reward = sel.get("selected_reward") or (
        sel.get("selected", {}).get("reward") if isinstance(sel.get("selected"), Mapping) else None
    )
    if not isinstance(selected_model, str) or selected_model not in cfg["models"]:
        raise ValueError(f"Invalid selected_model in selection.json: {selected_model!r}")
    if not isinstance(selected_reward, str) or selected_reward not in cfg["models"][selected_model]:
        raise ValueError(
            f"Invalid selected_reward {selected_reward!r} for model {selected_model!r} in selection.json"
        )
    # Deduplicated model scope per SWARM_PLAN Phase 3 step 3 (selected family + exposure)
    default_models = [selected_model]
    if "exposure" not in default_models and "exposure" in cfg["models"]:
        default_models.append("exposure")
    return {
        "final_seed": int(final_seed),
        "selected_model": selected_model,
        "selected_reward": selected_reward,
        "primary_name": f"{selected_model}/{selected_reward}",
        "default_models": default_models,
    }


def _load_unlocked_final_seed(selection_path: Path, cfg: dict[str, Any]) -> int:
    return _load_unlocked_final_selection(selection_path, cfg)["final_seed"]


def run_evaluation_command(
    *,
    split: str,
    experiment: str = "train",
    targets: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    models: Sequence[str] | None = None,
    max_workers: int = MAX_CONCURRENT_WORKERS,
    base_dir: Path | str = SWARM_RUNS_DIR,
    lock_path: Path | str = SCHEDULER_LOCK_PATH,
    selection_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run paired hybrid evaluations through the bounded worker pool."""
    if split not in ("dev", "final"):
        raise ValueError(f"split must be 'dev' or 'final', got {split!r}")
    if type(max_workers) is not int or not (1 <= max_workers <= MAX_CONCURRENT_WORKERS):
        raise ValueError(f"max_workers must be 1 or {MAX_CONCURRENT_WORKERS}, got {max_workers!r}")

    cfg = load_config()
    base_path = Path(base_dir)
    sel_path = Path(selection_path) if selection_path is not None else (base_path / "selection.json")

    primary_name: str | None = None
    if split == "dev":
        eval_seed = int(cfg["dev"]["seed"])
        episodes = int(cfg["dev"]["episodes"])
        model_filter = set(models) if models is not None else None
    else:
        sel_info = _load_unlocked_final_selection(sel_path, cfg)
        eval_seed = sel_info["final_seed"]
        episodes = int(cfg["final"]["episodes"])
        primary_name = sel_info["primary_name"]
        effective_models = list(models) if models is not None else sel_info["default_models"]
        model_filter = set(effective_models)

    target_list = list(cfg["targets"].keys()) if targets is None else list(targets)
    seed_list = [int(s) for s in (cfg["train"]["seeds"] if seeds is None else seeds)]

    # Assemble verified checkpoint maps per (target, train_seed)
    tasks: list[tuple[str, int, dict[str, dict[str, str]], Path]] = []
    for tgt in target_list:
        for s in seed_list:
            ckpt_map: dict[str, dict[str, str]] = {}
            for m, rewards in cfg["models"].items():
                if model_filter is not None and m not in model_filter:
                    continue
                for r in rewards:
                    job = TrainingJob(
                        job_id=f"{experiment}/{tgt}/{m}/{r}/{s}",
                        experiment=experiment,
                        target=tgt,
                        model=m,
                        reward=r,
                        seed=s,
                        steps=int(cfg["train"]["steps"]),
                        group="core" if m in ("dose_q", "exposure") else "remaining",
                        order_index=0,
                    )
                    ok, reason, doc = is_job_complete(job, base_path, expected_backend=cfg["backend"])
                    if not ok:
                        raise RuntimeError(
                            f"Cannot run {split} eval for ({tgt}, seed={s}): job {job.job_id} is not complete ({reason})"
                        )
                    label = f"{m}/{r}"
                    ckpt_map[label] = {
                        "model": m,
                        "reward": r,
                        "checkpoint_path": str(job.checkpoint_path(base_path)),
                        "checkpoint_sha256": doc["checkpoint_sha256"],
                    }
            out_dir = base_path / f"eval_{split}" / tgt / f"seed_{s}"
            tasks.append((tgt, s, ckpt_map, out_dir))

    results: list[dict[str, Any]] = []
    with SchedulerLock(lock_path, purpose=f"eval:{split}"):
        with BoundedWorkerPool(max_workers=min(max_workers, max(1, len(tasks)))) as pool:
            futs = [
                pool.submit(
                    _execute_eval_bundle_worker,
                    tgt, s, split, eval_seed, episodes, ckpt_map, str(out_dir), cfg,
                    str(sel_path) if split == "final" else None,
                    primary_name,
                )
                for tgt, s, ckpt_map, out_dir in tasks
            ]
            for fut in futs:
                results.append(fut.result())

    summary = {
        "split": split,
        "experiment": experiment,
        "eval_seed": eval_seed,
        "episodes": episodes,
        "primary_name": primary_name,
        "bundles": results,
        "provenance": collect_provenance(),
    }
    write_json_atomic(base_path / f"eval_{split}" / "eval_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Heavy script / notebook / replay runner (under SchedulerLock + nice 10)
# ---------------------------------------------------------------------------

def run_heavy_subprocess(
    cmd: Sequence[str],
    *,
    cwd: str | Path | None = None,
    run_id: str | None = None,
    extra_env: Mapping[str, str] | None = None,
    timeout_s: int | None = None,
    base_dir: Path | str = SWARM_RUNS_DIR,
    lock_path: Path | str = SCHEDULER_LOCK_PATH,
    acquire_lock: bool = True,
) -> dict[str, Any]:
    """Execute a heavy script, notebook, or replay verification under SchedulerLock + nice -n 10 + scoped env."""
    if not cmd:
        raise ValueError("Command cannot be empty")
    rid = run_id or f"script_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    out_dir = Path(base_dir) / "script_runs" / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"

    env = os.environ.copy()
    env.update(WORKER_ENV_VARS)
    if extra_env:
        env.update(extra_env)

    def _apply_nice_preexec() -> None:
        try:
            current = os.nice(0)
            if current < WORKER_NICE_INCREMENT:
                os.nice(WORKER_NICE_INCREMENT - current)
        except OSError:
            pass

    def _exec() -> dict[str, Any]:
        t0 = time.perf_counter()
        _append_log(log_path, f"EXEC nice_requested={WORKER_NICE_INCREMENT} cwd={cwd or os.getcwd()} cmd={list(cmd)}")
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            preexec_fn=_apply_nice_preexec,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        runtime_s = time.perf_counter() - t0
        (out_dir / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
        (out_dir / "stderr.txt").write_text(proc.stderr, encoding="utf-8")
        _append_log(log_path, f"EXIT returncode={proc.returncode} runtime={runtime_s:.2f}s")
        doc = {
            "run_id": rid,
            "cmd": list(cmd),
            "nice_requested": WORKER_NICE_INCREMENT,
            "cwd": str(cwd) if cwd is not None else os.getcwd(),
            "returncode": proc.returncode,
            "status": "complete" if proc.returncode == 0 else "failed",
            "runtime_s": round(runtime_s, 4),
            "stdout_path": str(out_dir / "stdout.txt"),
            "stderr_path": str(out_dir / "stderr.txt"),
            "log_path": str(log_path),
            "worker_env": dict(WORKER_ENV_VARS),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": collect_provenance(),
        }
        write_json_atomic(out_dir / "result.json", doc)
        return doc

    if acquire_lock:
        with SchedulerLock(lock_path, purpose=f"run-script:{rid}"):
            return _exec()
    return _exec()


# ---------------------------------------------------------------------------
# File-based job queue for cross-agent submission (`@eval`, `@export`, `@verifier`)
# ---------------------------------------------------------------------------

VALID_QUEUE_KINDS = ("train", "eval", "smoke", "benchmark", "notebook", "replay_verify", "script")


def _queue_dirs(queue_dir: Path | str = JOB_QUEUE_DIR) -> dict[str, Path]:
    root = Path(queue_dir)
    dirs = {name: root / name for name in ("pending", "running", "done", "failed")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def submit_queue_job(
    *,
    kind: str,
    submitted_by: str,
    payload: dict[str, Any],
    queue_dir: Path | str = JOB_QUEUE_DIR,
) -> Path:
    """Submit a heavy job ticket to `@runner`'s file-based queue (no lock required)."""
    if kind not in VALID_QUEUE_KINDS:
        raise ValueError(f"Unknown queue job kind {kind!r}; expected one of {VALID_QUEUE_KINDS}")
    dirs = _queue_dirs(queue_dir)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ticket_id = f"{ts}_{kind}_{uuid.uuid4().hex[:8]}"
    ticket = {
        "ticket_id": ticket_id,
        "kind": kind,
        "submitted_by": submitted_by,
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
        "payload": payload,
    }
    ticket_path = dirs["pending"] / f"{ticket_id}.json"
    return write_json_atomic(ticket_path, ticket)


def list_queue_status(queue_dir: Path | str = JOB_QUEUE_DIR) -> dict[str, list[dict[str, Any]]]:
    dirs = _queue_dirs(queue_dir)
    out: dict[str, list[dict[str, Any]]] = {}
    for state, d in dirs.items():
        items = []
        for p in sorted(d.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                data = {"ticket_id": p.stem, "parse_error": str(exc)}
            items.append(data)
        out[state] = items
    return out


def drain_queue(
    *,
    queue_dir: Path | str = JOB_QUEUE_DIR,
    base_dir: Path | str = SWARM_RUNS_DIR,
    lock_path: Path | str = SCHEDULER_LOCK_PATH,
    max_workers: int = MAX_CONCURRENT_WORKERS,
) -> dict[str, Any]:
    """Acquire SchedulerLock and execute all pending tickets in FIFO order."""
    dirs = _queue_dirs(queue_dir)
    processed: list[dict[str, Any]] = []

    with SchedulerLock(lock_path, purpose="drain-queue"):
        for pending_path in sorted(dirs["pending"].glob("*.json")):
            running_path = dirs["running"] / pending_path.name
            os.replace(pending_path, running_path)
            ticket = json.loads(running_path.read_text(encoding="utf-8"))
            kind = ticket["kind"]
            payload = ticket.get("payload", {})
            try:
                if kind == "train":
                    cfg = load_config()
                    jobs = build_job_plan(
                        cfg,
                        experiment=payload.get("experiment", "train"),
                        group=payload.get("group", "all"),
                        targets=payload.get("targets"),
                        models=payload.get("models"),
                        rewards=payload.get("rewards"),
                        seeds=payload.get("seeds"),
                        steps=payload.get("steps"),
                    )
                    res = run_training_jobs(
                        jobs,
                        cfg,
                        base_dir=base_dir,
                        max_workers=min(max_workers, int(payload.get("workers", max_workers))),
                        resume=bool(payload.get("resume", True)),
                        acquire_lock=False,
                    )
                    ok = res["repeat_failed"] == 0
                elif kind == "eval":
                    # Run eval without re-acquiring lock (already held)
                    res = _run_eval_unlocked_inner(payload, base_dir=base_dir, max_workers=max_workers)
                    ok = True
                elif kind == "smoke":
                    cfg = load_config()
                    models = payload.get("models")
                    jobs = build_job_plan(
                        cfg,
                        experiment=payload.get("experiment", "smoke"),
                        group="all",
                        targets=["y"],
                        models=models,
                        rewards=[payload.get("reward", "shaped")],
                        seeds=[int(payload.get("train_seed", 71))],
                        steps=int(payload.get("steps", 128)),
                    )
                    res = run_training_jobs(
                        jobs, cfg, base_dir=base_dir,
                        max_workers=min(max_workers, int(payload.get("workers", max_workers))),
                        resume=False, acquire_lock=False,
                    )
                    ok = res["repeat_failed"] == 0
                elif kind == "notebook":
                    nb_path = Path(payload["notebook"]).resolve()
                    out_nb = Path(payload.get("output_notebook", str(nb_path))).resolve()
                    cmd = [
                        sys.executable, "-m", "jupyter", "nbconvert",
                        "--to", "notebook", "--execute",
                        "--ExecutePreprocessor.timeout=" + str(int(payload.get("timeout_s", 1800))),
                        "--output", str(out_nb),
                        str(nb_path),
                    ]
                    res = run_heavy_subprocess(
                        cmd,
                        cwd=payload.get("cwd", str(nb_path.parent)),
                        run_id=ticket["ticket_id"],
                        timeout_s=payload.get("timeout_s"),
                        base_dir=base_dir,
                        acquire_lock=False,
                    )
                    ok = res["returncode"] == 0
                elif kind == "replay_verify":
                    script = payload.get("script", "fabrication_policy.py")
                    cwd = payload["cwd"]
                    cmd = [sys.executable, script]
                    res = run_heavy_subprocess(
                        cmd,
                        cwd=cwd,
                        run_id=ticket["ticket_id"],
                        timeout_s=payload.get("timeout_s"),
                        base_dir=base_dir,
                        acquire_lock=False,
                    )
                    ok = res["returncode"] == 0
                elif kind == "script":
                    cmd = payload["cmd"]
                    res = run_heavy_subprocess(
                        cmd,
                        cwd=payload.get("cwd"),
                        run_id=ticket["ticket_id"],
                        extra_env=payload.get("extra_env"),
                        timeout_s=payload.get("timeout_s"),
                        base_dir=base_dir,
                        acquire_lock=False,
                    )
                    ok = res["returncode"] == 0
                else:
                    raise ValueError(f"Unsupported queued kind for drain: {kind!r}")

                ticket["result"] = res
                ticket["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
                ticket["status"] = "done" if ok else "failed"
                dest = (dirs["done"] if ok else dirs["failed"]) / pending_path.name
                write_json_atomic(dest, ticket)
                running_path.unlink(missing_ok=True)
                processed.append({"ticket_id": ticket["ticket_id"], "kind": kind, "status": ticket["status"]})

            except Exception as exc:
                ticket["error"] = f"{type(exc).__name__}: {exc}"
                ticket["traceback"] = traceback.format_exc()
                ticket["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
                ticket["status"] = "failed"
                write_json_atomic(dirs["failed"] / pending_path.name, ticket)
                running_path.unlink(missing_ok=True)
                processed.append({
                    "ticket_id": ticket["ticket_id"],
                    "kind": kind,
                    "status": "failed",
                    "error": ticket["error"],
                })

    return {"processed_count": len(processed), "processed": processed}


def _run_eval_unlocked_inner(payload: dict[str, Any], *, base_dir: Path | str, max_workers: int) -> dict[str, Any]:
    """Internal helper for `drain_queue` when SchedulerLock is already held."""
    split = payload["split"]
    cfg = load_config()
    base_path = Path(base_dir)
    sel_path = Path(payload["selection_path"]) if "selection_path" in payload else (base_path / "selection.json")
    primary_name: str | None = None
    if split == "dev":
        eval_seed = int(cfg["dev"]["seed"])
        episodes = int(cfg["dev"]["episodes"])
        model_filter = set(payload["models"]) if payload.get("models") else None
    else:
        sel_info = _load_unlocked_final_selection(sel_path, cfg)
        eval_seed = sel_info["final_seed"]
        episodes = int(cfg["final"]["episodes"])
        primary_name = sel_info["primary_name"]
        effective_models = list(payload["models"]) if payload.get("models") else sel_info["default_models"]
        model_filter = set(effective_models)

    experiment = payload.get("experiment", "train")
    target_list = payload.get("targets") or list(cfg["targets"].keys())
    seed_list = [int(s) for s in (payload.get("seeds") or cfg["train"]["seeds"])]

    tasks = []
    for tgt in target_list:
        for s in seed_list:
            ckpt_map = {}
            for m, rewards in cfg["models"].items():
                if model_filter is not None and m not in model_filter:
                    continue
                for r in rewards:
                    job = TrainingJob(
                        job_id=f"{experiment}/{tgt}/{m}/{r}/{s}",
                        experiment=experiment, target=tgt, model=m, reward=r,
                        seed=s, steps=int(cfg["train"]["steps"]),
                        group="core" if m in ("dose_q", "exposure") else "remaining",
                        order_index=0,
                    )
                    ok, reason, doc = is_job_complete(job, base_path, expected_backend=cfg["backend"])
                    if not ok:
                        raise RuntimeError(f"Incomplete job {job.job_id}: {reason}")
                    ckpt_map[f"{m}/{r}"] = {
                        "model": m, "reward": r,
                        "checkpoint_path": str(job.checkpoint_path(base_path)),
                        "checkpoint_sha256": doc["checkpoint_sha256"],
                    }
            tasks.append((tgt, s, ckpt_map, base_path / f"eval_{split}" / tgt / f"seed_{s}"))

    results = []
    workers = min(max_workers, int(payload.get("workers", max_workers)), max(1, len(tasks)))
    with BoundedWorkerPool(max_workers=workers) as pool:
        futs = [
            pool.submit(
                _execute_eval_bundle_worker,
                tgt, s, split, eval_seed, episodes, ckpt_map, str(out_dir), cfg,
                str(sel_path) if split == "final" else None,
                primary_name,
            )
            for tgt, s, ckpt_map, out_dir in tasks
        ]
        for fut in futs:
            results.append(fut.result())

    summary = {
        "split": split, "experiment": experiment, "eval_seed": eval_seed,
        "episodes": episodes, "primary_name": primary_name, "bundles": results,
        "provenance": collect_provenance(),
    }
    write_json_atomic(base_path / f"eval_{split}" / "eval_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Phase 3 selection record helper
# ---------------------------------------------------------------------------

def save_selection_record(
    *,
    selected_model: str,
    selected_reward: str,
    experiment: str = "train",
    final_seed: int | None = None,
    verified_against_dev_table: bool = False,
    comparisons: Sequence[str] | None = None,
    notes: str = "",
    base_dir: Path | str = SWARM_RUNS_DIR,
) -> Path:
    """Save the frozen Phase 3 selection, checkpoint SHA-256s, code hash, and optional unlocked final seed."""
    cfg = load_config()
    if selected_model not in cfg["models"]:
        raise ValueError(f"Unknown model {selected_model!r}")
    if selected_reward not in cfg["models"][selected_model]:
        raise ValueError(f"Reward {selected_reward!r} not configured for {selected_model!r}")
    if final_seed is not None:
        if type(final_seed) is not int or final_seed < 0:
            raise ValueError(f"final_seed must be a nonnegative int, got {final_seed!r}")
        if final_seed in EXCLUDED_FINAL_SEEDS:
            raise ValueError(f"final_seed {final_seed} collides with reserved seeds {sorted(EXCLUDED_FINAL_SEEDS)}")

    base_path = Path(base_dir)
    # Collect verified checkpoint hashes for the selected model across all configured rewards + exposure
    models_to_freeze = [selected_model]
    if "exposure" not in models_to_freeze:
        models_to_freeze.append("exposure")

    frozen_checkpoints: dict[str, str] = {}
    for tgt in cfg["targets"]:
        for s in cfg["train"]["seeds"]:
            for m in models_to_freeze:
                for r in cfg["models"][m]:
                    job = TrainingJob(
                        job_id=f"{experiment}/{tgt}/{m}/{r}/{s}",
                        experiment=experiment, target=tgt, model=m, reward=r,
                        seed=int(s), steps=int(cfg["train"]["steps"]),
                        group="core" if m in ("dose_q", "exposure") else "remaining",
                        order_index=0,
                    )
                    ok, reason, doc = is_job_complete(job, base_path, expected_backend=cfg["backend"])
                    if not ok:
                        raise RuntimeError(f"Cannot freeze selection: {job.job_id} incomplete ({reason})")
                    frozen_checkpoints[job.job_id] = doc["checkpoint_sha256"]

    doc = {
        "frozen": True,
        "status": "unlocked" if final_seed is not None else "frozen",
        "selected": {"model": selected_model, "reward": selected_reward},
        "selected_model": selected_model,
        "selected_reward": selected_reward,
        "experiment": experiment,
        "verified_against_dev_table": bool(verified_against_dev_table),
        "final_seed": final_seed,
        "excluded_seeds": sorted(EXCLUDED_FINAL_SEEDS),
        "comparisons": list(comparisons) if comparisons is not None else (
            [f"{selected_model}/{r}" for r in cfg["models"][selected_model]]
            + ["exposure/shaped"]
            + list(cfg["comparators"])
            + list(cfg["baselines"])
        ),
        "frozen_checkpoints_sha256": frozen_checkpoints,
        "config_sha256": sha256_file(CONFIG_PATH),
        "notes": notes,
        "provenance": collect_provenance(),
    }
    return write_json_atomic(base_path / "selection.json", doc)


# ---------------------------------------------------------------------------
# Status reporting
# ---------------------------------------------------------------------------

def inspect_experiment_status(
    *,
    experiment: str = "train",
    group: str = "all",
    base_dir: Path | str = SWARM_RUNS_DIR,
) -> dict[str, Any]:
    cfg = load_config()
    jobs = build_job_plan(cfg, experiment=experiment, group=group)
    base_path = Path(base_dir)
    complete = []
    incomplete = []
    for job in jobs:
        ok, reason, doc = is_job_complete(job, base_path, expected_backend=cfg["backend"])
        if ok:
            complete.append(job.job_id)
        else:
            incomplete.append({"job_id": job.job_id, "reason": reason})
    snap = sample_resources()
    return {
        "experiment": experiment,
        "group": group,
        "total": len(jobs),
        "complete": len(complete),
        "incomplete": len(incomplete),
        "incomplete_details": incomplete[:20],
        "resources": snap.to_dict(),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="y_lab.run",
        description="Bounded single-scheduler runner (max 2 workers) for AtomFab 3.18.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Show the deterministic 60-job schedule (core 24 first).")
    p_plan.add_argument("--experiment", default="train")
    p_plan.add_argument("--group", choices=("all", "core", "remaining"), default="all")
    p_plan.add_argument("--json", action="store_true", dest="as_json")

    # status
    p_status = sub.add_parser("status", help="Show completion status and live resource metrics.")
    p_status.add_argument("--experiment", default="train")
    p_status.add_argument("--group", choices=("all", "core", "remaining"), default="all")

    # smoke
    p_smoke = sub.add_parser("smoke", help="Run SWARM_PLAN.md smoke test (128 steps, 4 episodes, y, seeds 71/72).")
    p_smoke.add_argument("--models", nargs="+", default=None)
    p_smoke.add_argument("--reward", default="shaped")
    p_smoke.add_argument("--steps", type=int, default=128)
    p_smoke.add_argument("--episodes", type=int, default=4)
    p_smoke.add_argument("--train-seed", type=int, default=71)
    p_smoke.add_argument("--eval-seed", type=int, default=72)
    p_smoke.add_argument("--experiment", default="smoke")
    p_smoke.add_argument("--workers", type=int, default=MAX_CONCURRENT_WORKERS)
    p_smoke.add_argument("--resume", action="store_true")

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Benchmark 1 vs 2 workers on identical smoke job list.")
    p_bench.add_argument("--models", nargs="+", default=None)
    p_bench.add_argument("--reward", default="shaped")
    p_bench.add_argument("--steps", type=int, default=128)
    p_bench.add_argument("--episodes", type=int, default=4)
    p_bench.add_argument("--train-seed", type=int, default=71)
    p_bench.add_argument("--eval-seed", type=int, default=72)

    # train
    p_train = sub.add_parser("train", help="Run training fits through the bounded scheduler.")
    p_train.add_argument("--experiment", default="train")
    p_train.add_argument("--group", choices=("all", "core", "remaining"), default="core")
    p_train.add_argument("--targets", nargs="+", default=None)
    p_train.add_argument("--models", nargs="+", default=None)
    p_train.add_argument("--rewards", nargs="+", default=None)
    p_train.add_argument("--seeds", nargs="+", type=int, default=None)
    p_train.add_argument("--steps", type=int, default=None)
    p_train.add_argument("--workers", type=int, default=MAX_CONCURRENT_WORKERS)
    p_train.add_argument("--no-resume", action="store_true")

    # eval
    p_eval = sub.add_parser("eval", help="Run paired hybrid evaluation (dev or unlocked final).")
    p_eval.add_argument("--split", choices=("dev", "final"), required=True)
    p_eval.add_argument("--experiment", default="train")
    p_eval.add_argument("--targets", nargs="+", default=None)
    p_eval.add_argument("--seeds", nargs="+", type=int, default=None)
    p_eval.add_argument("--models", nargs="+", default=None)
    p_eval.add_argument("--workers", type=int, default=MAX_CONCURRENT_WORKERS)

    # run-script
    p_script = sub.add_parser("run-script", help="Run a heavy script/notebook/replay under SchedulerLock + nice 10.")
    p_script.add_argument("--cwd", default=None)
    p_script.add_argument("--run-id", default=None)
    p_script.add_argument("--timeout", type=int, default=None)
    p_script.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (prefix with --).")

    # submit
    p_submit = sub.add_parser("submit", help="Submit a heavy job ticket to @runner's file-based queue.")
    p_submit.add_argument("--kind", choices=VALID_QUEUE_KINDS, required=True)
    p_submit.add_argument("--by", required=True, help="Submitting agent name (e.g. eval, export, verifier).")
    p_submit.add_argument("--payload-json", required=True, help="JSON string describing job parameters.")

    # queue-status
    sub.add_parser("queue-status", help="Inspect pending/running/done/failed queue tickets.")

    # drain-queue
    p_drain = sub.add_parser("drain-queue", help="Execute pending queue tickets under SchedulerLock.")
    p_drain.add_argument("--workers", type=int, default=MAX_CONCURRENT_WORKERS)

    # save-selection
    p_sel = sub.add_parser("save-selection", help="Freeze Phase 3 selection record and optional unlocked final seed.")
    p_sel.add_argument("--model", required=True)
    p_sel.add_argument("--reward", required=True)
    p_sel.add_argument("--experiment", default="train")
    p_sel.add_argument("--final-seed", type=int, default=None)
    p_sel.add_argument("--verified", action="store_true")
    p_sel.add_argument("--notes", default="")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "plan":
        cfg = load_config()
        jobs = build_job_plan(cfg, experiment=args.experiment, group=args.group)
        if args.as_json:
            print(json.dumps([j.to_dict() for j in jobs], indent=2))
        else:
            core_n = sum(1 for j in jobs if j.group == "core")
            rem_n = sum(1 for j in jobs if j.group == "remaining")
            print(f"Planned {len(jobs)} jobs (core={core_n}, remaining={rem_n}, shuffle_seed={cfg['train']['shuffle_seed']})")
            for j in jobs:
                print(f"  [{j.order_index:02d}] ({j.group:9s}) {j.job_id}  steps={j.steps}")
        return 0

    if args.command == "status":
        print(json.dumps(inspect_experiment_status(experiment=args.experiment, group=args.group), indent=2))
        return 0

    if args.command == "smoke":
        report = run_smoke(
            models=args.models, reward=args.reward, steps=args.steps, episodes=args.episodes,
            train_seed=args.train_seed, eval_seed=args.eval_seed, experiment=args.experiment,
            max_workers=args.workers, resume=args.resume,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["all_passed"] else 1

    if args.command == "benchmark":
        report = run_benchmark(
            models=args.models, reward=args.reward, steps=args.steps, episodes=args.episodes,
            train_seed=args.train_seed, eval_seed=args.eval_seed,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["checks"]["all_identical_decisions_and_checkpoints"] else 1

    if args.command == "train":
        cfg = load_config()
        jobs = build_job_plan(
            cfg, experiment=args.experiment, group=args.group,
            targets=args.targets, models=args.models, rewards=args.rewards,
            seeds=args.seeds, steps=args.steps,
        )
        summary = run_training_jobs(
            jobs, cfg, max_workers=args.workers, resume=not args.no_resume,
        )
        print(json.dumps(summary, indent=2))
        return 0 if summary["repeat_failed"] == 0 else 1

    if args.command == "eval":
        summary = run_evaluation_command(
            split=args.split, experiment=args.experiment,
            targets=args.targets, seeds=args.seeds, models=args.models,
            max_workers=args.workers,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "run-script":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        doc = run_heavy_subprocess(cmd, cwd=args.cwd, run_id=args.run_id, timeout_s=args.timeout)
        print(json.dumps(doc, indent=2))
        return 0 if doc["returncode"] == 0 else doc["returncode"]

    if args.command == "submit":
        payload = json.loads(args.payload_json)
        path = submit_queue_job(kind=args.kind, submitted_by=args.by, payload=payload)
        print(json.dumps({"submitted": str(path)}, indent=2))
        return 0

    if args.command == "queue-status":
        print(json.dumps(list_queue_status(), indent=2))
        return 0

    if args.command == "drain-queue":
        res = drain_queue(max_workers=args.workers)
        print(json.dumps(res, indent=2))
        return 0 if all(p["status"] == "done" for p in res["processed"]) else 1

    if args.command == "save-selection":
        path = save_selection_record(
            selected_model=args.model,
            selected_reward=args.reward,
            experiment=args.experiment,
            final_seed=args.final_seed,
            verified_against_dev_table=args.verified,
            notes=args.notes,
        )
        print(json.dumps({"selection_saved": str(path)}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
