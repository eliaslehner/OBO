"""Run only the first 128 original updates in a new directory. No model selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT / "research/original")
    args = parser.parse_args()
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    os.environ["CUPY_CACHE_DIR"] = str(work / "cupy")
    sys.path.insert(0, str(args.source / "atomfab/hackathon"))
    from experiment7 import train
    import cupy as cp
    import numpy as np

    seed = 7103
    src = args.source / "results/experiment7"
    (work / "buffers").mkdir()
    (work / "checkpoints").mkdir()
    for ext in ("json", "npz"):
        shutil.copyfile(src / f"buffers/{seed}.{ext}", work / f"buffers/{seed}.{ext}")
    train.OUT = train.WORK = work
    train.MILESTONES = (0, 128)
    train.prepare(seed)
    devices = {}

    def inspect(frame, event, result):
        if frame.f_code is train.fit.__code__ and event == "return":
            for key in ("x", "nxt", "mask", "current", "params", "target", "q", "grads"):
                arrays = frame.f_locals[key]
                if not isinstance(arrays, list):
                    arrays = [arrays]
                devices[key] = [dict(shape=list(a.shape), dtype=str(a.dtype), device=a.device.id)
                                for a in arrays if isinstance(a, cp.ndarray)]
                assert len(devices[key]) == len(arrays) and all(a.device.id == 0 for a in arrays)

    probe = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits", "-lms", "100"],
                             stdout=subprocess.PIPE, text=True)
    samples = []
    reader = Thread(target=lambda: samples.extend(probe.stdout))
    reader.start()
    try:
        time.sleep(.2)
        sys.setprofile(inspect)
        train.fit(seed)
        cp.cuda.Stream.null.synchronize()
    finally:
        sys.setprofile(None)
        probe.terminate()
        reader.join()
    assert devices and samples
    hashes = {p.name: digest(p) for p in (work / "checkpoints").glob("*-128.npz")}
    records = json.loads((src / f"checkpoints/{seed}.json").read_bytes())
    original = {f"{r['method']}-{seed}-128.npz": r["sha256"] for r in records if r["updates"] == 128}
    stats = [list(map(int, row.strip().split(","))) for row in samples]
    data = dict(seed=seed, updates=128, batch=train.BATCH, python=sys.version.split()[0],
                numpy=np.__version__, cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                nvidia_smi=dict(samples=len(stats), peak_utilization_percent=max(r[0] for r in stats),
                                peak_memory_MiB=max(r[1] for r in stats), scope="whole device"),
                buffer_sha256=digest(work / f"buffers/{seed}.npz"),
                trainer_sha256=digest(Path(train.__file__)), tensors=devices,
                checkpoints_sha256=hashes, matches_archived_hashes=hashes == original)
    (work / "prefix.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
