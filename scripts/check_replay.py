"""Check the frozen archive and optionally rerun the ZIP verifier and notebook."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from build_zip import ARCHIVE, EXPECTED, NAMES, SUBMISSION


def check_members():
    if sha256(ARCHIVE.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Unexpected ZIP hash")
    expected = json.loads((SUBMISSION / "members.json").read_bytes())
    with ZipFile(ARCHIVE) as package:
        if tuple(package.namelist()) != NAMES:
            raise ValueError("Unexpected file list")
        for name in NAMES:
            if sha256(package.read(name)).hexdigest() != expected[name]:
                raise ValueError(f"Hash mismatch for {name}")
    print(f"Verified the archive and all {len(NAMES)} member hashes.", flush=True)


def diagnose(folder):
    """Report the first differing paired trajectory after a failed verification."""
    sys.path.insert(0, str(folder))
    import fabrication_policy as verifier
    report = verifier.load_report()
    root = report["evaluation_seed"]
    for i in range(5):
        live = verifier.replay(i + 1)
        for controller, row in live.items():
            saved = report["runs"][controller][i]
            for key in verifier.TIMINGS:
                row["metrics"][key] = None
            if row == saved:
                continue
            print(f"Episode {i+1}, {controller}, training {report['training']['training_seeds']}, "
                  f"root {root}, baseline index {i}, saved seed {saved['episode_seed']}, "
                  f"live seed {row['episode_seed']}")
            from itertools import zip_longest
            for index, (a, b) in enumerate(zip_longest(saved["frames"], row["frames"])):
                if a != b:
                    print(f"First different frame {index} (0 is reset). Saved {a}, live {b}")
                    return
            print("Identical frames. Other fields differ:", [k for k in saved if saved[k] != row.get(k)])
            return


def notebook(folder):
    if sys.platform == "win32" and sys.version_info[:2] == (3, 11):
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    os.environ["IPYTHONDIR"] = str(folder / "ipython")
    os.environ["JUPYTER_RUNTIME_DIR"] = str(folder / "jupyter-runtime")
    import nbformat
    from nbclient import NotebookClient
    # The only data file in the notebook working directory is the submitted ZIP.
    shutil.copyfile(ARCHIVE, folder / ARCHIVE.name)
    doc = nbformat.read(SUBMISSION / "OBO.ipynb", as_version=4)
    code = [cell for cell in doc.cells if cell.cell_type == "code"]

    def output(cell):
        if any(o.output_type != "stream" or o.name != "stdout" for o in cell.outputs):
            raise ValueError(f"Unexpected output in {cell.id}")
        return "".join(o.text for o in cell.outputs)

    expected = [output(cell) for cell in code]
    client = NotebookClient(doc, timeout=300, kernel_name="python3",
                            resources={"metadata": {"path": str(folder)}})
    client.execute()
    if [output(cell) for cell in code] != expected:
        raise ValueError("Live notebook output differs from published output")
    print(f"Matched every output in {len(code)} executed code cells.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run the original 20-trajectory check on CPU.")
    parser.add_argument("--notebook", action="store_true", help="Run all cells and compare saved outputs.")
    args = parser.parse_args()
    check_members()
    if not (args.live or args.notebook):
        return
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    import jax
    deps = json.loads((SUBMISSION / "source" / "training.json").read_bytes())["versions"]
    print(platform.system(), platform.machine(), platform.python_version(),
          {k: version(k) for k in (*deps, "jaxlib")}, jax.devices(), flush=True)
    with TemporaryDirectory() as work:
        folder = Path(work)
        if args.live:
            extracted = folder / "fabrication"
            with ZipFile(ARCHIVE) as package:
                package.extractall(extracted)
            try:
                subprocess.run([sys.executable, "fabrication_policy.py"], cwd=extracted, check=True)
            except subprocess.CalledProcessError:
                diagnose(extracted)
                raise
        if args.notebook:
            notebook(folder)


if __name__ == "__main__":
    main()
