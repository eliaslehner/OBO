"""Restore an isolated working tree for the unmodified study modules."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZipInfo

BASE = Path(__file__).resolve().parent
SUBMISSION = BASE.parent / "submission"
DEMO = "combined-7103-2048.npz"


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_sources():
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        checksum, path = line.split("  ", 1)
        if digest((BASE / path).read_bytes()) != checksum:
            raise ValueError(f"SHA-256 mismatch for {path}")


def restore_fits(folder):
    expected = read(folder / "freeze.json")["inputs"]["hashes"]
    # Preserve the 20 repeated initializations as identical bytes without storing copies.
    weights = SUBMISSION / "source" / DEMO
    if weights.exists():
        demo = weights.read_bytes()
    else:
        with ZipFile(SUBMISSION / "fabrication.zip") as bundle:
            demo = bundle.read(DEMO)
    if digest(demo) != expected[f"checkpoints/{DEMO}"]:
        raise ValueError("Submission model does not match the recorded first fit")
    unique = {digest(demo): demo}
    with ZipFile(BASE / "snapshots.zip") as bundle:
        for name in bundle.namelist():
            data = bundle.read(name)
            if digest(data) != expected["checkpoints/" + name]:
                raise ValueError(name)
            unique[digest(data)] = data
    for name, checksum in expected.items():
        path = folder / name
        if not path.exists() and name.startswith("checkpoints/") and path.suffix == ".npz":
            path.write_bytes(unique[checksum])
        if digest(path.read_bytes()) != checksum:
            raise ValueError(name)


def restore_potentials(simulator, work):
    """The original freeze hashes each Tersoff file with Windows line endings."""
    frozen = read(BASE / "original/results/experiment8/freeze.json")["inputs"]["files"]
    required = {key: sha for key, sha in frozen.items() if key.endswith(".tersoff")}
    sources = {f"atomfab/atomfab_gym/data/{p.name}": p for p in (simulator / "data").glob("*.tersoff")}
    if required.keys() != sources.keys():
        raise ValueError("Unexpected set of Tersoff potentials")
    for key, source in sources.items():
        data = source.read_bytes()
        if digest(data) != required[key]:
            # GitHub's pinned source ZIP stores LF. Restore CRLF only in the working copy.
            data = data.replace(b"\n", b"\r\n")
        if digest(data) != required[key]:
            raise ValueError(f"Tersoff potential differs from the original experiment: {key}")
        (work / key).write_bytes(data)


def prepare(work, fresh=None):
    """Create one new directory. No source, installed package or archive is modified."""
    import atomfab_gym

    check_sources()
    work = work.resolve()
    if work.is_relative_to(BASE / "original"):
        raise ValueError("Use a new folder outside the archive")
    work.mkdir(parents=True, exist_ok=False)
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        name = line.split("  ", 1)[1]
        if not name.startswith("original/"):
            continue
        rel = Path(name).relative_to("original")
        if fresh and rel.parts[:2] == ("results", f"experiment{fresh}"):
            if rel.parts[2] not in ("PROTOCOL.md", "initial"):
                continue
        path = work / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BASE / name, path)

    # These hashes originally covered an in-tree simulator. Restore it from the pinned install.
    simulator = Path(atomfab_gym.__file__).resolve().parent
    for source in simulator.rglob("*"):
        if source.suffix in (".py", ".json") and "__pycache__" not in source.parts:
            path = work / "atomfab/atomfab_gym" / source.relative_to(simulator)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)
    restore_potentials(simulator, work)
    results = work / "results"
    notice = results / "experiment8/initial/notice.txt"
    notice.rename(notice.with_name("README.md"))
    if fresh != 7:
        restore_fits(results / "experiment7")

    # The original loader reads only these five entries. This new container
    # deliberately has a different hash from the full historical submission.
    exp3 = results / "experiment3"
    hashes = read(exp3 / "freeze.json")["inputs"]["models"]
    with ZipFile(exp3 / "fabrication.zip", "x") as archive:
        for model in sorted((exp3 / "models/y-risk").glob("*.json")):
            key = model.relative_to(exp3 / "models").as_posix()
            data = model.read_bytes()
            if digest(data) != hashes[key]:
                raise ValueError(key)
            archive.writestr(ZipInfo("models/" + key), data)
    (work / "atomfab/runs/experiment7").mkdir(parents=True)
    sys.path.insert(0, str(work / "atomfab/hackathon"))
    from experiment5.run import tree_hash
    recorded = read(results / "experiment6/freeze.json")["inputs"]["gym"]
    if tree_hash(work / "atomfab/atomfab_gym") != recorded:
        raise ValueError("Installed AtomFab sources differ from the frozen study")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--fresh", type=int, choices=[7, 8],
                        help="Set up for an independent study instead of restoring its results")
    options = parser.parse_args()
    prepare(options.work, options.fresh)
    print("Prepared", options.work)
