"""Rebuild the classical controls and the discrete feasibility certificates.

Only the three model-based reference policies use goal-specific Bellman
tables. No training or inference code for the neural agent uses these tables.
Run as python -m experiment7.references [--cuda] before drawing the test.
"""
import argparse
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np

from atomfab_gym.agents.reference import baseline
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.simulation.training_transitions import FABRICATION_RATES, SENSITIVE_RATES
from experiment5.design import THREE, archived
from experiment5.develop import exact_law
from experiment5.solver import Cuda, Table
from experiment6.policy import DamageGraph
from experiment3.fit import classes
from y_lab.contract import ATOMFAB_DIR, REPO_ROOT, planner_two, sha256_file, write_json_atomic

METHODS = ("random", "greedy", "dose_aware", "planner_two", "planner", "exp3", "exp6", "dp")
OUTPUT = REPO_ROOT / "results/experiment7/references"
TABLES = Path(os.environ.get("ATOMFAB_REFS_DIR", ATOMFAB_DIR / "runs/experiment7/refs"))


def _static(plan):
    """Reconstruct only the plan's public, invariant observation fields."""
    design, settings = plan.structure, plan.settings
    if (plan.manual or plan.backend != "hybrid" or settings.scenario != "fabrication"
            or (design.nx, design.ny) != (3, 2) or not 3 <= design.dopant_count <= 6):
        raise ValueError("Expected randomized 3x2 hybrid fabrication plans with 3-6 Si")
    lattice = Lattice(design.nx, design.ny)
    sensitive = np.isin(lattice.ids, design.sensitive)
    rates = np.empty((len(lattice.ids), 3, 4), dtype=np.float32)
    for mask, law in ((~sensitive, FABRICATION_RATES), (sensitive, SENSITIVE_RATES)):
        events = np.column_stack((law.exchange, law.unintended, law.damage))
        rates[mask] = np.column_stack((events, 1 - events.sum(axis=1)))
    return dict(neighbors=lattice.neighbors.astype(np.int32),
                protected=np.isin(lattice.ids, design.protected).astype(np.int8),
                target_si=np.isin(lattice.ids, design.target)[None].astype(np.int8),
                site_rates=rates)


class Graph(DamageGraph):
    """Generalize experiment 3's lexicographic state index to 3 through 6 Si."""

    def __init__(self, plan, *, edges=True):
        obs = _static(plan)
        self.signature = self.task(obs)
        self.limits = plan.settings.actions, plan.settings.exposure
        self.target = plan.structure.target
        self.prior, groups = classes(obs)
        editable = np.flatnonzero(~obs["protected"].astype(bool)).tolist()
        self.index = {sites: i for i, sites in enumerate(combinations(editable, len(self.target)))}
        self.sites = np.array(list(self.index), dtype=np.int32)
        self.goal = self.index[self.target]
        if not edges:
            return

        # A low site number is a high bit, so lexicographic tuples correspond
        # to descending integer bit masks. This avoids a Python loop per edge.
        bits = 1 << np.arange(23, -1, -1, dtype=np.int32)
        keys = bits[self.sites].sum(axis=1, dtype=np.int32)
        neighbors = obs["neighbors"][self.sites]
        legal = ((keys[:, None, None] & bits[neighbors]) == 0) & (obs["protected"][neighbors] == 0)
        row, atom, direction = np.nonzero(legal)
        focus = neighbors[row, atom, direction]
        moved = keys[row] ^ bits[self.sites[row, atom]] ^ bits[focus]
        self.before = row.astype(np.int32)
        self.after = np.searchsorted(-keys, -moved).astype(np.int32)
        if not legal.any(axis=(1, 2)).all() or not np.array_equal(keys[self.after], moved):
            raise ValueError("Isolated configuration or illegal exchange")
        self.edge_class = groups[focus]
        self.first = np.searchsorted(row, np.arange(len(keys)))
        self.base_command = (9 * atom + 3 * direction).astype(np.uint8)
        lookup = np.full(legal.shape, -1, dtype=np.int32)
        lookup[row, atom, direction] = self.after
        x = lookup[row, atom, (direction + 1) % 3]
        y = lookup[row, atom, (direction + 2) % 3]
        self.alt1 = np.where(x >= 0, x, np.where(y >= 0, y, self.before))
        self.alt2 = np.where(y >= 0, y, self.alt1)
        self.edge = lookup.reshape(len(keys), -1)

    price = 0.

    def probabilities(self, law, dose):
        return super().probabilities(law, dose), self.price * dose

    def backups(self, values, probabilities):
        transition, charge = probabilities
        return super().backups(values, transition) - charge


class JointCuda(Cuda):
    """Experiment 5's CUDA layout, now charging both damage and exposure."""

    def __init__(self, g):
        os.environ.setdefault("CUPY_CACHE_DIR", str(ATOMFAB_DIR / "runs/experiment7/cupy"))
        super().__init__(g)
        # law[..., 2] holds p * P(damage). Terminal damage has no continuation.
        self.kernel = self.cp.RawKernel(r"""
        extern "C" __global__ void advance(
            int n, int goal, int low, int high, double price,
            const int *first, const int *edges, const double *law,
            const double *prior, double *current, unsigned char *actions) {
            int k = blockIdx.x * blockDim.x + threadIdx.x;
            int b = low + k / n;
            if (b > high) return;
            int s = k % n;
            double best = -1.e100;
            int code = 255;
            for (int d = 1; d <= 3 && d <= b; d++) {
                const double *v = prior + (b-d)*n;
                for (int i = first[s]; i < first[s+1]; i++) {
                    const int *e = edges + 5*i;
                    const double *p = law + 4*(3*e[3]+d-1);
                    double q = p[0]*v[e[0]] + p[3]*v[s]
                             + (p[1]*0.5)*(v[e[1]] + v[e[2]]) - p[2] - price*d;
                    if (q > best) {
                        best = q;
                        code = e[4] + d-1;
                    }
                }
            }
            current[b*n+s] = (s == goal) ? 1.0 : best;
            actions[b*n+s] = code;
        }
        """, "advance", options=("--fmad=false",))

    def __call__(self, law, p, q):
        coefficients = law.copy()
        coefficients[..., 2] *= p
        return super().__call__(self.graph, coefficients, q)


def _solver(g, cuda):
    if cuda:
        return JointCuda(g)

    def solve(law, p, q):
        model = g.priced(p)
        model.price = q
        return model.solve(law)

    return solve


def _panel(graph, tables):
    # As in Gym evaluate, replace random with baseline("random", seed=i)
    # on the i-th episode. No other comparator draws policy randomness.
    return {**{k: baseline(k) for k in METHODS[:3]}, "planner_two": planner_two,
            "planner": baseline("planner"), **{k: Table(graph, tables[k]) for k in METHODS[-3:]}}


def _model_tables(g, solve):
    models = dict(archived(g))
    if tuple(models) != (401, 503, 601, 701, 809):
        raise ValueError("Unexpected archived fits")
    pooled = np.mean(list(models.values()), axis=0)
    return dict(exp3=solve(models[401], 0., 0.)[0],
                exp6=solve(pooled, 1., 0.)[0],
                dp=solve(exact_law(g, 1.), 0., 0.)[0])


def controllers(plan, *, cuda=False):
    g = Graph(plan)
    return _panel(g, _model_tables(g, _solver(g, cuda)))


def load_controllers(plan):
    """Load immutable, hash-checked reference policies for the declared task."""
    index = json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))
    expected = index["plans"][plan.digest]["tables"]
    g = Graph(plan, edges=False)
    tables = {}
    for name in METHODS[-3:]:
        path = TABLES / plan.digest / (name + ".npy")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = (g.limits[0] + 1, g.limits[1] + 1, len(g.sites))
        if a.dtype != np.uint8 or a.shape != shape or sha256(a).hexdigest() != expected[name]:
            raise ValueError(f"Incorrect {name} table for {plan.structure.name}")
        tables[name] = a
    return _panel(g, tables)


def build(cuda):
    from .design import plans

    manifest = dict(exp3_seed=401, exp6_seeds=[401, 503, 601, 701, 809],
                    archive_sha256=sha256_file(THREE / "fabrication.zip"),
                    methods=METHODS, plans={})
    old = json.loads((OUTPUT.parent.parent / "experiment6/freeze.json").read_text())
    for case, plan in plans().items():
        graph = Graph(plan)
        tables = _model_tables(graph, _solver(graph, cuda))
        hashes = {k: sha256(t).hexdigest() for k, t in tables.items()}
        if case in ("original", "centered") and hashes["exp6"] != old["tables"][case]["risk"]:
            raise ValueError(f"{case} disagrees with experiment 6")
        dest = TABLES / plan.digest
        dest.mkdir(parents=True, exist_ok=True)
        for key, table in tables.items():
            path = dest / (key + ".npy")
            if path.exists() and sha256(np.load(path, mmap_mode="r")).hexdigest() == hashes[key]:
                continue
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, table, allow_pickle=False)
            tmp.replace(path)
        manifest["plans"][plan.digest] = dict(case=case, states=len(graph.sites), tables=hashes)
        print(case, len(graph.sites), "reference states", flush=True)
    path = OUTPUT / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError("Rebuilt tables disagree with the manifest")
    else:
        write_json_atomic(path, manifest)
    for plan in plans().values():
        load_controllers(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    build(parser.parse_args().cuda)
