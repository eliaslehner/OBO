"""Import the frozen studies unchanged on Windows."""
import os
import sys
from importlib import util
from importlib.machinery import PathFinder

if sys.platform == "win32":
    import msvcrt

    # Only the previous runner imports fcntl. Provide its two operations
    # during that import, without installing a replacement for other users.
    LOCK_EX, LOCK_NB, LOCK_UN = 2, 4, 8

    def flock(fd, operation):
        if operation not in (LOCK_EX | LOCK_NB, LOCK_UN):
            raise ValueError("Unsupported lock operation")
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_UNLCK if operation == LOCK_UN else msvcrt.LK_NBLCK, 1)
        except PermissionError as exc:
            raise BlockingIOError("Experiment is already running") from exc

    previous = sys.modules.get("fcntl")
    try:
        sys.modules["fcntl"] = sys.modules[__name__]
        from y_lab.run import SchedulerLock
    finally:
        if previous is None:
            del sys.modules["fcntl"]
        else:
            sys.modules["fcntl"] = previous
else:
    from y_lab.run import SchedulerLock


class _DeferUMA:
    """JAX MD 0.2.29 eagerly imports an unrelated model that requires Triton."""

    @staticmethod
    def find_spec(fullname, path, target=None):
        if fullname == "jax_md._nn.uma":
            spec = PathFinder.find_spec(fullname, path)
            if spec:
                spec.loader = util.LazyLoader(spec.loader)
                return spec


def prepare_md():
    if sys.platform == "win32" and "jax_md" not in sys.modules:
        sys.meta_path.insert(0, _DeferUMA)
        try:
            from jax_md import simulate  # noqa: F401
        finally:
            sys.meta_path.remove(_DeferUMA)
