"""Frozen settings for the fourth study. Results from other studies are read-only."""
import json
from pathlib import Path

import numpy as np

from y_lab.contract import ATOMFAB_DIR, REPO_ROOT

SRC = Path(__file__).parent
OUTPUT = REPO_ROOT / "results/experiment4"
RUN = ATOMFAB_DIR / "runs/experiment4"
FACTORS = (0., .25, .5, .75, 1.)
FITS = 5
N = 800
DEV_SEED, DEV_N = 42681357, 384
PRICES = (0., .004, .008, .010, .012, .014, .016, .018, .020, .022,
          .024, .026, .028, .030, .035, .040, .050)
LOCK = RUN / "scheduler.lock"


def read(path):
    return json.loads(Path(path).read_text())


def seeds(seed, n):
    """Match Gym's scenario generator exactly."""
    return [int(s.generate_state(1, dtype=np.uint64)[0])
            for s in np.random.SeedSequence(seed).spawn(n)]
