"""Build only the missing lookup tables and check every original table digest."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def rebuild(work, cuda=False):
    sys.path.insert(0, str(work / "atomfab/hackathon"))
    from experiment7 import references as ref
    from experiment7.design import plans

    manifest = json.loads((ref.OUTPUT / "manifest.json").read_bytes())
    for case, plan in plans().items():
        graph = ref.Graph(plan)
        tables = ref._model_tables(graph, ref._solver(graph, cuda))
        saved = manifest["plans"][plan.digest]["tables"]
        if {k: sha256(v).hexdigest() for k, v in tables.items()} != saved:
            raise ValueError(f"{case} action tables differ")
        folder = ref.TABLES / plan.digest
        folder.mkdir(parents=True, exist_ok=True)
        for key, table in tables.items():
            dest = folder / f"{key}.npy"
            if not dest.exists():
                with dest.open("xb") as file:
                    np.save(file, table, allow_pickle=False)
        ref.load_controllers(plan)
        print(case, "all three action tables verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="directory created by prepare.py")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    rebuild(args.work.resolve(), args.cuda)
