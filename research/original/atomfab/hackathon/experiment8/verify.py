"""Audit provenance, all trajectory endpoints and a predetermined live replay subset."""
import csv
import gzip
import json
from itertools import chain
import math
from . import OUT
from .analysis import read_trials
from .run import draw, evaluate, jobs, path_for, records, sha, read, FIELDS


def check_tables(draws, replay=True):
    count = commands = repeated = 0
    read_trials()
    if set((OUT / "trajectories").glob("*.jsonl.gz")) != {path_for(j) for j in jobs(draws)}:
        raise ValueError("Unexpected trajectory file set")
    with gzip.open(OUT / "trials.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        for job in jobs(draws):
            for r in records(job):
                t = r["trial"]
                if next(rows) != {k: str(t[k]) for k in FIELDS}:
                    raise ValueError(f"Trial mismatch at {count}")
                steps = r["steps"]
                if (len(steps) != t["steps"] or
                        not math.isclose(sum(s["dwell_s"] for s in steps), t["dwell_s"]) or
                        not math.isclose(sum(s["electrons"] for s in steps), t["electrons"]) or
                        sum(s["vacancy"] is not None for s in steps) != t["damage"] or
                        (t["complete"] and (t["distance"] or sorted(steps[-1]["si"]) != sorted(r["target"])))):
                    raise ValueError(f"Invalid trajectory at {count}")
                count += 1
                commands += len(steps)
                # First seed, variant zero, conservative. All primary policies and all voltage settings.
                if (replay and t["index"] == 0 and t["variant"] == 0 and t["scenario"] == "conservative"):
                    if evaluate(t) != r:
                        raise ValueError(f"Replay mismatch at {t}")
                    repeated += 1
        if next(rows, None) is not None or count != 25600 or (replay and repeated != 56):
            raise ValueError("Incorrect trial count")
    return count, commands, repeated


def digests():
    paths = chain(OUT.glob("*.csv"), (OUT / "trajectories").glob("*.jsonl.gz"),
                  (OUT / name for name in ("trials.csv.gz", "freeze.json", "holdout.json", "recoil_summary.json")))
    return {p.relative_to(OUT).as_posix(): sha(p) for p in sorted(paths)}


def verify():
    receipt = OUT / "digests.json"
    draws = draw()
    hashes = digests()
    if receipt.exists() and read(receipt) != hashes:
        raise ValueError("Archive digests changed")
    n, steps, repeated = check_tables(draws)
    if not receipt.exists():
        receipt.write_bytes((json.dumps(hashes, indent=2) + "\n").encode())
    lines = [
        "AtomFab Gym 0.6.3 | Experiment 8",
        f"Freeze {sha(OUT / 'freeze.json')} at {read(OUT / 'freeze.json')['utc']}",
        f"Draw   {sha(OUT / 'holdout.json')} at {read(OUT / 'holdout.json')['utc']}",
        "PASS  Protocol, source, simulator, selection logs and five checkpoint hashes",
        f"PASS  {len(draws)*100} distinct scenario seeds, disjoint from earlier draws and development",
        f"PASS  {n} paired trials, {steps} commands reconciled with trajectory blocks",
        f"PASS  {repeated} live replays identical including actions, events, endpoints and delivered dose",
        f"PASS  {len(hashes)} archive SHA-256 digests in digests.json (text normalized to LF)",
    ]
    text = "\n".join(lines) + "\n"
    (OUT / "VERIFICATION.txt").write_bytes(text.encode())
    print(text)


if __name__ == "__main__":
    verify()
