"""Refit every checkpoint in a separate scratch folder from the saved transitions."""
import os
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from . import train
from .design import WORK, OUT, SEEDS, VARIANTS


def repeat():
    WORK.mkdir(exist_ok=True,parents=True)
    os.environ.setdefault("CUPY_CACHE_DIR",str(WORK/"cupy"))
    with TemporaryDirectory(dir=WORK) as tmp:
        target=Path(tmp)
        (target/"checkpoints").mkdir()
        try:
            for seed in SEEDS:
                train.OUT=OUT
                train.prepare(seed)
                train.OUT=target
                train.fit(seed)
                for name in VARIANTS:
                    for step in train.MILESTONES:
                        rel=f"checkpoints/{name}-{seed}-{step}.npz"
                        with np.load(target/rel) as new, np.load(OUT/rel) as original:
                            for field in ("w","v","out","blind"):
                                np.testing.assert_array_equal(original[field],new[field])
                print(seed,"all parameter arrays identical",flush=True)
        finally:
            train.OUT=OUT


if __name__=="__main__":
    repeat()
