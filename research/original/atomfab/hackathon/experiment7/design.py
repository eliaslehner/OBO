"""Fixed target families. Only training resets may enter replay memory."""
from itertools import combinations
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.evaluation.policy import EvaluationPlan

SRC = Path(__file__).resolve().parent
OUT = SRC.parents[2] / "results/experiment7"
WORK = SRC.parents[1] / "runs/experiment7"
SEEDS = (7103, 7207, 7307, 7411, 7517)
VARIANTS = ("sparse", "distance", "damage", "dose", "combined", "blind")
TARGETS = dict(A1=(0, 1, 2, 3), A2=(2, 3, 4, 19), B1=(8, 9, 10, 11),
               B2=(0, 1, 2, 9), C1=(1, 3, 5, 9), C2=(0, 1, 11, 16),
               original=(3, 11, 12, 13), centered=(10, 11, 12, 20),
               trimer=(0, 1, 7), ring=(0, 1, 2, 7, 8, 9))
VALID = dict(V1=(0, 1, 2, 4), V2=(1, 2, 3, 11), V3=(0, 1, 2, 12), V4=(1, 2, 3, 5))
N_VAL = 100


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def design(name, sites):
    return StructureDesign(name, 3, 2, sites, protected=(6,), sensitive=(4, 11))


def plan(name, sites, n):
    return EvaluationPlan(design(name, sites), RunSettings(3, 18, 32),
                          episodes=n, backend="hybrid", si_slots=6)


def plans():
    return {k: plan(k, v, 4000 if len(v) == 4 else 500) for k, v in TARGETS.items()}


def validation_plans():
    return {k: plan(k, v, N_VAL) for k, v in VALID.items()}


def env_for(p):
    return FabricationEnv(p.structure, p.settings, si_slots=p.si_slots, backend=p.backend)


def seeds(root, n):
    return [int(s.generate_state(1, dtype=np.uint64)[0]) for s in np.random.SeedSequence(root).spawn(n)]


def parity(lattice, sites):
    return int(lattice.hops[0, list(sites)].sum() % 2)


def geometry(lattice, sites):
    # The degree sequence uses physical bonds including the periodic seam.
    degree = sorted(lattice.adj[np.ix_(sites, sites)].sum(0).tolist())
    xyz = lattice.positions[list(sites)]
    d2 = (lattice.delta(xyz[:, None] - xyz) ** 2).sum(2) / lattice.bond**2
    return dict(degree=degree, d2=sorted(np.rint(d2[np.triu_indices(len(sites), 1)]).astype(int).tolist()))


def training():
    lat = Lattice(3, 2)
    rng = np.random.default_rng(770003)
    groups = {}
    for sites in combinations([i for i in range(24) if i != 6], 4):
        if sites in TARGETS.values() or sites in VALID.values():
            continue
        degree = tuple(sorted(lat.adj[np.ix_(sites, sites)].sum(0).tolist()))
        if sum(degree) < 4 or max(degree) > 2:
            continue
        groups.setdefault((degree, bool({4, 11}.intersection(sites))), []).append(sites)
    result = [TARGETS["A1"], TARGETS["A2"]]
    for group in groups.values():
        result.extend(group[i] for i in rng.choice(len(group), size=8, replace=False))
    return [(sites, 3 if parity(lat, sites) else (2 if i % 4 < 2 else 4))
            for i, sites in enumerate(result)]


def register():
    lat = Lattice(3, 2)
    train = training()
    valid = list(VALID.values())
    seen = {t for t, d in train}
    assert sorted(seen.intersection(TARGETS.values())) == [TARGETS["A1"], TARGETS["A2"]]
    assert not seen.intersection(valid) and not set(valid).intersection(TARGETS.values())
    # One exchange flips sublattice-count parity. No train/validation reset
    # can equal a displacement-three A reset, even under a different goal.
    assert all((parity(lat, t) + d) % 2 == 0 for t, d in train + [(t, 3) for t in valid])
    assert all(parity(lat, TARGETS[k]) == 0 for k in ("A1", "A2"))
    for i in "12":
        assert geometry(lat, TARGETS["A"+i]) == geometry(lat, TARGETS["B"+i])
    # Entire bond-count classes excluded, stronger than holding out one orbit.
    for t in seen.union(valid):
        degree = geometry(lat, t)["degree"]
        assert sum(degree) >= 4 and max(degree) < 3
    for k in ("C1", "C2"):
        assert sum(geometry(lat, TARGETS[k])["degree"]) < 4
    for k in ("original", "centered"):
        assert max(geometry(lat, TARGETS[k])["degree"]) == 3
    path = OUT / "split.json"
    if path.exists():
        raise FileExistsError(path)
    for k, p in (plans() | validation_plans()).items():
        p.save(OUT / "plans" / f"{k}.json")
    write(path, dict(registered=now(), design_sha256=sha(Path(__file__)), fits=SEEDS,
                     variants=VARIANTS, train=[dict(sites=t, displacement=d, **geometry(lat, t)) for t,d in train],
                     validation=VALID, test=TARGETS,
                     geometry={k: geometry(lat,t) for k,t in (VALID | TARGETS).items()}))
    print(len(train), "training targets", path)


if __name__ == "__main__":
    register()
