"""Adaptive macOS / Apple Silicon resource monitoring and concurrency throttling."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import re
import subprocess
import time
from typing import Any, Callable, Sequence

from .contract import MAX_CONCURRENT_WORKERS

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - psutil is installed in .venv
    psutil = None


# ---------------------------------------------------------------------------
# Default thresholds tuned for Apple M1 (8 cores, 16 GiB RAM, shared host)
# ---------------------------------------------------------------------------

DEFAULT_RSS_TARGET_MIB = 4096.0          # Hard target: combined training worker RSS < 4 GiB
DEFAULT_RSS_THROTTLE_MIB = 3276.0        # Throttle to 1 worker before crossing 4 GiB
DEFAULT_RSS_PAUSE_MIB = 4352.0           # Pause new dispatches if RSS exceeds 4.25 GiB
DEFAULT_RSS_RESUME_MIB = 2560.0          # Allow 2 workers again once RSS is comfortably below

DEFAULT_CPU_THROTTLE_PCT = 75.0          # Preserve ~25% system CPU headroom
DEFAULT_CPU_RESUME_PCT = 68.0
DEFAULT_LOAD_PER_CORE_THROTTLE = 0.85
DEFAULT_LOAD_PER_CORE_RESUME = 0.72

DEFAULT_MEM_FREE_PCT_WARN = 20.0         # memory_pressure free % threshold for throttling
DEFAULT_MEM_FREE_PCT_CRIT = 10.0         # memory_pressure free % threshold for pausing
DEFAULT_MEM_FREE_PCT_RESUME = 25.0

DEFAULT_AVAIL_MEM_WARN_MIB = 2048.0      # < 2 GiB available -> throttle
DEFAULT_AVAIL_MEM_CRIT_MIB = 1024.0      # < 1 GiB available -> pause
DEFAULT_AVAIL_MEM_RESUME_MIB = 2560.0    # >= 2.5 GiB available -> eligible to resume

DEFAULT_SWAP_OUT_DELTA_WARN_MIB = 64.0   # Active swap-out surge between samples -> throttle
DEFAULT_SWAP_USED_DELTA_WARN_MIB = 128.0 # Rapid swap growth -> throttle
DEFAULT_SWAP_USED_HIGH_MIB = 3072.0      # Elevated swap usage (paired with growth) -> throttle

DEFAULT_SUSTAINED_CPU_SAMPLES = 2
DEFAULT_STABILITY_SAMPLES = 3


@dataclass(frozen=True)
class ResourceSnapshot:
    timestamp: float
    monitoring_reliable: bool
    probe_errors: tuple[str, ...]
    cpu_count: int
    cpu_percent: float | None
    load_1m: float | None
    load_per_core: float | None
    mem_total_mib: float | None
    mem_available_mib: float | None
    mem_used_pct: float | None
    memory_pressure_level: int | None       # macOS kern.memorystatus_vm_pressure_level: 1=normal, 2=warn, 4=crit
    memory_free_pct: float | None           # macOS `memory_pressure -Q` free percentage
    swap_total_mib: float | None
    swap_used_mib: float | None
    swap_out_mib_total: float | None
    worker_rss_mib: float
    worker_rss_by_pid: dict[int, float]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["probe_errors"] = list(self.probe_errors)
        data["worker_rss_by_pid"] = {str(k): round(v, 2) for k, v in self.worker_rss_by_pid.items()}
        return data


@dataclass(frozen=True)
class ConcurrencyDecision:
    target_workers: int          # 0 = pause dispatching, 1 = throttled/safe, 2 = full parallel
    action: str                  # "run_two", "throttle_one", "pause", "fallback_one"
    reasons: tuple[str, ...]
    reclaim_idle_worker: bool    # True when RSS pressure warrants shrinking pool to 1
    snapshot: ResourceSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_workers": self.target_workers,
            "action": self.action,
            "reasons": list(self.reasons),
            "reclaim_idle_worker": self.reclaim_idle_worker,
            "snapshot": self.snapshot.to_dict(),
        }


# ---------------------------------------------------------------------------
# Low-level macOS & process probes (fast, timeout-bounded, fail-safe)
# ---------------------------------------------------------------------------

def _run_cmd(args: Sequence[str], timeout: float = 2.0) -> str | None:
    try:
        out = subprocess.check_output(
            list(args),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
        )
        return out.strip()
    except Exception:
        return None


def probe_memory_pressure_level() -> int | None:
    """Query macOS `kern.memorystatus_vm_pressure_level` (1=normal, 2=warn, 4=critical)."""
    out = _run_cmd(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"])
    if out is None:
        return None
    try:
        return int(out.strip())
    except ValueError:
        return None


def probe_memory_free_pct() -> float | None:
    """Query macOS `memory_pressure -Q` system-wide memory free percentage."""
    out = _run_cmd(["memory_pressure", "-Q"], timeout=2.5)
    if not out:
        return None
    match = re.search(r"free percentage:\s*([0-9]+(?:\.[0-9]+)?)%", out, re.IGNORECASE)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def probe_swap_usage() -> tuple[float | None, float | None, float | None]:
    """Return `(swap_total_mib, swap_used_mib, swap_out_mib_total)` via psutil + sysctl fallback."""
    total_mib: float | None = None
    used_mib: float | None = None
    sout_mib: float | None = None

    if psutil is not None:
        try:
            sm = psutil.swap_memory()
            total_mib = sm.total / (1024.0 * 1024.0)
            used_mib = sm.used / (1024.0 * 1024.0)
            sout_mib = getattr(sm, "sout", 0) / (1024.0 * 1024.0)
        except Exception:
            pass

    if total_mib is None or used_mib is None:
        out = _run_cmd(["sysctl", "vm.swapusage"])
        if out:
            m_tot = re.search(r"total\s*=\s*([0-9.]+)([KMG]?)", out)
            m_use = re.search(r"used\s*=\s*([0-9.]+)([KMG]?)", out)
            scale = {"K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "": 1.0}
            if m_tot:
                total_mib = float(m_tot.group(1)) * scale.get(m_tot.group(2), 1.0)
            if m_use:
                used_mib = float(m_use.group(1)) * scale.get(m_use.group(2), 1.0)

    return total_mib, used_mib, sout_mib


def probe_worker_rss_mib(worker_pids: Sequence[int]) -> tuple[float, dict[int, float]]:
    """Measure RSS (in MiB) for active worker PIDs (including any direct children)."""
    by_pid: dict[int, float] = {}
    unique_pids = [int(p) for p in dict.fromkeys(worker_pids) if p is not None and int(p) > 0]
    if not unique_pids:
        return 0.0, by_pid

    if psutil is not None:
        for pid in unique_pids:
            try:
                proc = psutil.Process(pid)
                rss_bytes = proc.memory_info().rss
                for child in proc.children(recursive=True):
                    try:
                        rss_bytes += child.memory_info().rss
                    except Exception:
                        pass
                by_pid[pid] = rss_bytes / (1024.0 * 1024.0)
            except Exception:
                continue
        return float(sum(by_pid.values())), by_pid

    # Fallback to `ps`
    out = _run_cmd(["ps", "-o", "pid=,rss=", "-p", ",".join(str(p) for p in unique_pids)])
    if out:
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2:
                try:
                    pid_val = int(parts[0])
                    rss_kb = float(parts[1])
                    by_pid[pid_val] = rss_kb / 1024.0
                except ValueError:
                    continue
    return float(sum(by_pid.values())), by_pid


def sample_resources(
    worker_pids: Sequence[int] = (),
    *,
    cpu_sample_interval: float = 0.05,
) -> ResourceSnapshot:
    """Collect a full system and worker resource snapshot."""
    errors: list[str] = []
    cpu_count = os.cpu_count() or 1

    cpu_pct: float | None = None
    if psutil is not None:
        try:
            cpu_pct = float(psutil.cpu_percent(interval=cpu_sample_interval))
        except Exception as exc:
            errors.append(f"psutil.cpu_percent: {exc}")
    else:
        errors.append("psutil unavailable for cpu_percent")

    load_1m: float | None = None
    load_per_core: float | None = None
    try:
        load_1m = float(os.getloadavg()[0])
        load_per_core = load_1m / max(1, cpu_count)
    except Exception as exc:
        errors.append(f"os.getloadavg: {exc}")

    mem_total_mib: float | None = None
    mem_available_mib: float | None = None
    mem_used_pct: float | None = None
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            mem_total_mib = vm.total / (1024.0 * 1024.0)
            mem_available_mib = vm.available / (1024.0 * 1024.0)
            mem_used_pct = float(vm.percent)
        except Exception as exc:
            errors.append(f"psutil.virtual_memory: {exc}")
    else:
        errors.append("psutil unavailable for virtual_memory")

    pressure_level = probe_memory_pressure_level()
    memory_free_pct = probe_memory_free_pct()
    if pressure_level is None and memory_free_pct is None:
        errors.append("macOS memory pressure probes unavailable")

    swap_total_mib, swap_used_mib, swap_out_mib_total = probe_swap_usage()
    if swap_used_mib is None:
        errors.append("swap usage probe unavailable")

    worker_rss_mib, worker_rss_by_pid = probe_worker_rss_mib(worker_pids)

    # Monitoring is reliable only if we have BOTH CPU/load AND memory visibility.
    has_cpu = cpu_pct is not None or load_per_core is not None
    has_mem = (mem_available_mib is not None) and (
        pressure_level is not None or memory_free_pct is not None
    )
    monitoring_reliable = has_cpu and has_mem

    return ResourceSnapshot(
        timestamp=time.time(),
        monitoring_reliable=monitoring_reliable,
        probe_errors=tuple(errors),
        cpu_count=cpu_count,
        cpu_percent=cpu_pct,
        load_1m=load_1m,
        load_per_core=load_per_core,
        mem_total_mib=mem_total_mib,
        mem_available_mib=mem_available_mib,
        mem_used_pct=mem_used_pct,
        memory_pressure_level=pressure_level,
        memory_free_pct=memory_free_pct,
        swap_total_mib=swap_total_mib,
        swap_used_mib=swap_used_mib,
        swap_out_mib_total=swap_out_mib_total,
        worker_rss_mib=worker_rss_mib,
        worker_rss_by_pid=worker_rss_by_pid,
    )


# ---------------------------------------------------------------------------
# Adaptive concurrency controller
# ---------------------------------------------------------------------------

class AdaptiveConcurrencyController:
    """Bounded adaptive concurrency controller (hard cap = 2 workers).

    - Defaults to 1 worker if resource monitoring is unreliable.
    - Pauses dispatching (0 workers) under critical memory pressure.
    - Throttles to 1 worker under elevated memory pressure, high worker RSS,
      active swap surge, or sustained CPU contention.
    - Resumes 2 workers only after `stability_samples` consecutive healthy checks.
    """

    def __init__(
        self,
        max_workers: int = MAX_CONCURRENT_WORKERS,
        *,
        rss_throttle_mib: float = DEFAULT_RSS_THROTTLE_MIB,
        rss_pause_mib: float = DEFAULT_RSS_PAUSE_MIB,
        rss_resume_mib: float = DEFAULT_RSS_RESUME_MIB,
        cpu_throttle_pct: float = DEFAULT_CPU_THROTTLE_PCT,
        cpu_resume_pct: float = DEFAULT_CPU_RESUME_PCT,
        load_per_core_throttle: float = DEFAULT_LOAD_PER_CORE_THROTTLE,
        load_per_core_resume: float = DEFAULT_LOAD_PER_CORE_RESUME,
        mem_free_pct_warn: float = DEFAULT_MEM_FREE_PCT_WARN,
        mem_free_pct_crit: float = DEFAULT_MEM_FREE_PCT_CRIT,
        mem_free_pct_resume: float = DEFAULT_MEM_FREE_PCT_RESUME,
        avail_mem_warn_mib: float = DEFAULT_AVAIL_MEM_WARN_MIB,
        avail_mem_crit_mib: float = DEFAULT_AVAIL_MEM_CRIT_MIB,
        avail_mem_resume_mib: float = DEFAULT_AVAIL_MEM_RESUME_MIB,
        swap_out_delta_warn_mib: float = DEFAULT_SWAP_OUT_DELTA_WARN_MIB,
        swap_used_delta_warn_mib: float = DEFAULT_SWAP_USED_DELTA_WARN_MIB,
        swap_used_high_mib: float = DEFAULT_SWAP_USED_HIGH_MIB,
        sustained_cpu_samples: int = DEFAULT_SUSTAINED_CPU_SAMPLES,
        stability_samples: int = DEFAULT_STABILITY_SAMPLES,
        sampler: Callable[[Sequence[int]], ResourceSnapshot] | None = None,
    ) -> None:
        if type(max_workers) is not int or not (1 <= max_workers <= MAX_CONCURRENT_WORKERS):
            raise ValueError(
                f"max_workers must be an int between 1 and {MAX_CONCURRENT_WORKERS}, got {max_workers!r}"
            )
        self.max_workers = max_workers
        self.rss_throttle_mib = float(rss_throttle_mib)
        self.rss_pause_mib = float(rss_pause_mib)
        self.rss_resume_mib = float(rss_resume_mib)
        self.cpu_throttle_pct = float(cpu_throttle_pct)
        self.cpu_resume_pct = float(cpu_resume_pct)
        self.load_per_core_throttle = float(load_per_core_throttle)
        self.load_per_core_resume = float(load_per_core_resume)
        self.mem_free_pct_warn = float(mem_free_pct_warn)
        self.mem_free_pct_crit = float(mem_free_pct_crit)
        self.mem_free_pct_resume = float(mem_free_pct_resume)
        self.avail_mem_warn_mib = float(avail_mem_warn_mib)
        self.avail_mem_crit_mib = float(avail_mem_crit_mib)
        self.avail_mem_resume_mib = float(avail_mem_resume_mib)
        self.swap_out_delta_warn_mib = float(swap_out_delta_warn_mib)
        self.swap_used_delta_warn_mib = float(swap_used_delta_warn_mib)
        self.swap_used_high_mib = float(swap_used_high_mib)
        self.sustained_cpu_samples = max(1, int(sustained_cpu_samples))
        self.stability_samples = max(1, int(stability_samples))
        self._sampler = sampler or sample_resources

        self._current_workers: int = max_workers
        self._consecutive_cpu_high: int = 0
        self._consecutive_healthy: int = 0
        self._prev_swap_used_mib: float | None = None
        self._prev_swap_out_mib: float | None = None
        self._history: list[ConcurrencyDecision] = []

    @property
    def current_workers(self) -> int:
        return self._current_workers

    @property
    def history(self) -> list[ConcurrencyDecision]:
        return list(self._history)

    def evaluate_snapshot(self, snap: ResourceSnapshot) -> ConcurrencyDecision:
        """Compute concurrency decision from a ResourceSnapshot with hysteresis."""
        # Swap deltas relative to previous observation
        swap_used_delta = 0.0
        swap_out_delta = 0.0
        if snap.swap_used_mib is not None and self._prev_swap_used_mib is not None:
            swap_used_delta = max(0.0, snap.swap_used_mib - self._prev_swap_used_mib)
        if snap.swap_out_mib_total is not None and self._prev_swap_out_mib is not None:
            swap_out_delta = max(0.0, snap.swap_out_mib_total - self._prev_swap_out_mib)
        self._prev_swap_used_mib = snap.swap_used_mib
        self._prev_swap_out_mib = snap.swap_out_mib_total

        # Fail-safe: unreliable monitoring -> strictly 1 worker
        if not snap.monitoring_reliable:
            self._consecutive_healthy = 0
            self._current_workers = 1
            decision = ConcurrencyDecision(
                target_workers=1,
                action="fallback_one",
                reasons=("resource_monitoring_unreliable", *snap.probe_errors),
                reclaim_idle_worker=False,
                snapshot=snap,
            )
            self._history.append(decision)
            return decision

        # 1. Check critical memory pressure -> pause new dispatches (target_workers = 0)
        pause_reasons: list[str] = []
        if snap.memory_pressure_level is not None and snap.memory_pressure_level >= 4:
            pause_reasons.append(f"critical_memory_pressure_level={snap.memory_pressure_level}")
        if snap.memory_free_pct is not None and snap.memory_free_pct <= self.mem_free_pct_crit:
            pause_reasons.append(f"critical_memory_free_pct={snap.memory_free_pct:.1f}%")
        if snap.mem_available_mib is not None and snap.mem_available_mib < self.avail_mem_crit_mib:
            pause_reasons.append(f"critical_available_mem={snap.mem_available_mib:.0f}MiB")
        if snap.worker_rss_mib >= self.rss_pause_mib:
            pause_reasons.append(f"worker_rss_exceeds_pause_limit={snap.worker_rss_mib:.0f}MiB")

        if pause_reasons:
            self._consecutive_healthy = 0
            self._current_workers = 0
            decision = ConcurrencyDecision(
                target_workers=0,
                action="pause",
                reasons=tuple(pause_reasons),
                reclaim_idle_worker=True,
                snapshot=snap,
            )
            self._history.append(decision)
            return decision

        # 2. Check throttle conditions -> 1 worker
        throttle_reasons: list[str] = []
        reclaim_worker = False

        if snap.memory_pressure_level is not None and snap.memory_pressure_level >= 2:
            throttle_reasons.append(f"elevated_memory_pressure_level={snap.memory_pressure_level}")
            reclaim_worker = True
        if snap.memory_free_pct is not None and snap.memory_free_pct <= self.mem_free_pct_warn:
            throttle_reasons.append(f"low_memory_free_pct={snap.memory_free_pct:.1f}%")
            reclaim_worker = True
        if snap.mem_available_mib is not None and snap.mem_available_mib < self.avail_mem_warn_mib:
            throttle_reasons.append(f"low_available_mem={snap.mem_available_mib:.0f}MiB")
            reclaim_worker = True
        if snap.worker_rss_mib >= self.rss_throttle_mib:
            throttle_reasons.append(f"worker_rss_high={snap.worker_rss_mib:.0f}MiB")
            reclaim_worker = True

        # Swap activity detection
        if swap_out_delta >= self.swap_out_delta_warn_mib:
            throttle_reasons.append(f"active_swap_out={swap_out_delta:.1f}MiB")
            reclaim_worker = True
        if swap_used_delta >= self.swap_used_delta_warn_mib:
            throttle_reasons.append(f"swap_growth={swap_used_delta:.1f}MiB")
            reclaim_worker = True
        if (
            snap.swap_used_mib is not None
            and snap.swap_used_mib >= self.swap_used_high_mib
            and (swap_out_delta > 4.0 or swap_used_delta > 8.0)
        ):
            throttle_reasons.append(f"high_active_swap={snap.swap_used_mib:.0f}MiB")
            reclaim_worker = True

        # Sustained CPU contention detection
        cpu_high = (
            (snap.cpu_percent is not None and snap.cpu_percent > self.cpu_throttle_pct)
            or (snap.load_per_core is not None and snap.load_per_core > self.load_per_core_throttle)
        )
        if cpu_high:
            self._consecutive_cpu_high += 1
        else:
            self._consecutive_cpu_high = 0

        if self._consecutive_cpu_high >= self.sustained_cpu_samples:
            detail = (
                f"cpu={snap.cpu_percent:.1f}%"
                if snap.cpu_percent is not None
                else f"load_per_core={snap.load_per_core:.2f}"
            )
            throttle_reasons.append(f"sustained_cpu_contention({detail})")

        if throttle_reasons:
            self._consecutive_healthy = 0
            self._current_workers = 1
            decision = ConcurrencyDecision(
                target_workers=1,
                action="throttle_one",
                reasons=tuple(throttle_reasons),
                reclaim_idle_worker=reclaim_worker,
                snapshot=snap,
            )
            self._history.append(decision)
            return decision

        # 3. No critical or throttle signals: handle recovery / steady state
        if self.max_workers == 1:
            self._current_workers = 1
            decision = ConcurrencyDecision(
                target_workers=1,
                action="throttle_one",
                reasons=("configured_single_worker",),
                reclaim_idle_worker=False,
                snapshot=snap,
            )
            self._history.append(decision)
            return decision

        # Check strict resume headroom before stepping back up from 0/1 -> 2
        can_resume_two = (
            (snap.memory_pressure_level is None or snap.memory_pressure_level <= 1)
            and (snap.memory_free_pct is None or snap.memory_free_pct >= self.mem_free_pct_resume)
            and (snap.mem_available_mib is None or snap.mem_available_mib >= self.avail_mem_resume_mib)
            and (snap.worker_rss_mib < self.rss_resume_mib)
            and (snap.cpu_percent is None or snap.cpu_percent <= self.cpu_resume_pct)
            and (snap.load_per_core is None or snap.load_per_core <= self.load_per_core_resume)
            and (swap_out_delta < 16.0)
            and (swap_used_delta < 32.0)
        )

        if self._current_workers < self.max_workers:
            if can_resume_two:
                self._consecutive_healthy += 1
                if self._consecutive_healthy >= self.stability_samples:
                    self._current_workers = self.max_workers
                    decision = ConcurrencyDecision(
                        target_workers=self.max_workers,
                        action="run_two",
                        reasons=("stability_restored",),
                        reclaim_idle_worker=False,
                        snapshot=snap,
                    )
                else:
                    # Step from paused (0) -> 1 immediately once non-critical, wait for stability before 2
                    self._current_workers = 1
                    decision = ConcurrencyDecision(
                        target_workers=1,
                        action="throttle_one",
                        reasons=(
                            f"awaiting_stability({self._consecutive_healthy}/{self.stability_samples})",
                        ),
                        reclaim_idle_worker=False,
                        snapshot=snap,
                    )
            else:
                self._consecutive_healthy = 0
                self._current_workers = 1
                decision = ConcurrencyDecision(
                    target_workers=1,
                    action="throttle_one",
                    reasons=("headroom_below_resume_threshold",),
                    reclaim_idle_worker=False,
                    snapshot=snap,
                )
        else:
            self._consecutive_healthy = self.stability_samples
            decision = ConcurrencyDecision(
                target_workers=self.max_workers,
                action="run_two",
                reasons=("healthy",),
                reclaim_idle_worker=False,
                snapshot=snap,
            )

        self._history.append(decision)
        return decision

    def decide(self, worker_pids: Sequence[int] = ()) -> ConcurrencyDecision:
        """Take a fresh resource snapshot and return the updated concurrency decision."""
        snap = self._sampler(worker_pids)
        return self.evaluate_snapshot(snap)
