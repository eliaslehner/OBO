"""Experiment-wide constants and paths. Keep the two previous studies immutable."""
from datetime import datetime, timezone
import json
from pathlib import Path

from y_lab.contract import ATOMFAB_DIR, REPO_ROOT, load_config
from y_lab.run import BoundedWorkerPool

CFG = load_config()
TARGETS = ("y-risk", "y")
SEEDS = (401, 503, 601, 701, 809)
OLD_SEEDS = tuple(CFG["train"]["seeds"])
PANELS = ("reach", "controls")
DEV_SEED = 657860969
EPISODES = {"dev": {"y-risk": 64, "y": 64}, "final": {"y-risk": 800, "y": 240}}
SRC = Path(__file__).parent
OUTPUT = REPO_ROOT / "results/experiment3"
RUN = ATOMFAB_DIR / "runs/experiment3"
MODELS = RUN / "models"
LOCK = RUN / "scheduler.lock"


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def parallel(function, jobs):
    with BoundedWorkerPool(2) as pool:
        futures = [(job, pool.submit(function, *job)) for job in jobs]
        for job, future in futures:
            print(now(), *job, future.result(), flush=True)
