"""Optional CUDA implementation of experiment 3's Bellman table."""
from statistics import median
from time import perf_counter

import numpy as np

from . import compat  # Load the original runner on Windows before importing its users.
from experiment3.policy import Controller
from experiment4.policy import PricedGraph, shifted
from experiment4.environment import make_env


def graph():
    with make_env(1) as env:
        return PricedGraph(env.reset(seed=17)[0])


def cpu(g, law, price):
    g.price = price
    return g.solve(law)


# Each thread owns one (budget, occupancy). States at a fixed horizon
# depend only on the previous horizon. Dose then sorted edge order matches
# the reference tie rule. Suppress FMA contraction to keep float64 equality.
_KERNEL = r"""
extern "C" __global__ void advance(
    int n, int goal, int low, int high, double price,
    const int *first, const int *edges, const double *law,
    const double *prior, double *current, unsigned char *actions) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int b = low + k / n;
    if (b > high) return;
    int state = k % n;
    double best = -1.e100;
    int code = 255;
    for (int d = 1; d <= 3 && d <= b; d++) {
        const double *v = prior + (b-d)*n;
        for (int i = first[state]; i < first[state+1]; i++) {
            const int *e = edges + 5*i;
            const double *p = law + 4*(3*e[3]+d-1);
            double q = p[0]*v[e[0]] + p[3]*v[state]
                     + (p[1]*0.5)*(v[e[1]] + v[e[2]]) - price*d;
            if (q > best) {
                best = q;
                code = e[4] + d-1;
            }
        }
    }
    current[b*n+state] = (state == goal) ? 1.0 : best;
    actions[b*n+state] = code;
}
"""


class Cuda:
    def __init__(self, g):
        import cupy as cp

        self.cp = cp
        self.graph = g
        self.kernel = cp.RawKernel(_KERNEL, "advance", options=("--fmad=false",))
        self.first = cp.asarray(np.append(g.first, len(g.before)), dtype=cp.int32)
        edges = np.column_stack((g.after, g.alt1, g.alt2, g.edge_class, g.base_command))
        self.edges = cp.asarray(edges, dtype=cp.int32, order="C")

    def __call__(self, g, law, price):
        cp = self.cp
        if g is not self.graph or law.shape != g.prior.shape:
            raise ValueError("Incompatible graph or rates")
        steps, units = g.limits
        n = len(g.sites)
        rates = cp.asarray(law, dtype=cp.float64, order="C")
        table = cp.full((steps + 1, units + 1, n), 255, dtype=cp.uint8)
        prior = cp.zeros((units + 1, n), dtype=cp.float64)
        prior[:, g.goal] = 1.
        current = prior.copy()
        for t in range(1, steps + 1):
            low, high = max(1, units - 3 * (steps - t)), units - (steps - t)
            if low <= high:
                args = (np.int32(n), np.int32(g.goal), np.int32(low), np.int32(high),
                        np.float64(price), self.first, self.edges, rates, prior, current, table[t])
                self.kernel((((high - low + 1)*n + 127)//128,), (128,), args)
            prior, current = current, prior
        return table.get(), prior[units].get()


def compare(g, solver, repeats=3):
    """Warm both solvers and time completed calls including host transfers."""
    law = shifted(g.prior, .9)
    results = {}
    reference = cpu(g, law, .018)
    for name, run in (("numpy", cpu), ("cuda", solver)):
        run(g, law, .018)
        seconds = []
        for _ in range(repeats):
            start = perf_counter()
            table, values = run(g, law, .018)
            seconds.append(perf_counter() - start)
            np.testing.assert_array_equal(table, reference[0])
            np.testing.assert_array_equal(values, reference[1])
        results[name + "_seconds"] = seconds
        results[name + "_median_s"] = median(seconds)
    cp = solver.cp
    results.update(device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
                   cupy=cp.__version__, runtime=cp.cuda.runtime.runtimeGetVersion(),
                   table_entries=table.size, identical=True)
    return results


class Table(Controller):
    """Same public action mapping as experiment 3. No access to test rates."""
    def __init__(self, g, table):
        self.graph = g
        self.table = table


def switch_mask(g):
    return (g.sites == 11).any(axis=1)


def switched(g, empty, occupied):
    # The table is indexed afresh by the observed occupancy after every action.
    return np.where(switch_mask(g), occupied, empty)
