"""Inductive edge Q network. No layout ID, reset seed or decision table."""
from functools import lru_cache
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import shortest_path

WIDTH = 48
HIDDEN = 32


@lru_cache(maxsize=4)
def topology(neighbors_bytes, protected_bytes):
    """Only graph distances, independent of both silicon positions and goal."""
    nb = np.frombuffer(neighbors_bytes, np.int32).reshape(-1, 3)
    blocked = np.frombuffer(protected_bytes, np.int8).astype(bool)
    adj = np.zeros((len(nb), len(nb)), np.float32)
    adj[np.arange(len(nb))[:, None], nb] = 1
    editable = adj.copy()
    editable[blocked, :] = editable[:, blocked] = 0
    return adj / 3, shortest_path(editable, directed=False, unweighted=True)


def potential(costs, sites):
    matrix = costs[sites]
    return matrix[linear_sum_assignment(matrix)].sum()


# Columns carrying goal information, including every matching/occupancy term.
GOAL = [base + scale + 1 for base in (0, 12) for scale in (0, 4, 8)] + [
    24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]


def features(obs, blind=False):
    """Return one row per active slot × direction × dose, plus the legal mask.

    This is a polynomial graph convolution. X, AX and A²X have separate
    trainable projections at each endpoint in the first neural layer.
    No coordinates or absolute site labels enter the readout.
    """
    si, nb = obs["si_at_site"], obs["neighbors"]
    sites = np.flatnonzero(si)
    sites = sites[np.argsort(obs["atom_at_site"][sites])]
    origin = np.repeat(sites, 3)
    dest = nb[sites].ravel()
    mask = obs["action_mask"][:len(dest)*3].astype(bool)
    legal = mask[::3]
    adj, hops = topology(nb.tobytes(), obs["protected"].tobytes())
    rates = obs["site_rates"]
    risk = rates[:, 0, 2] > .1
    goal = np.zeros_like(si) if blind else obs["target_si"][0]
    x = np.column_stack((si, goal, obs["protected"], risk)).astype(np.float32)
    messages = adj @ x
    nodes = np.column_stack((x, messages, adj @ messages))
    edges = np.zeros((len(dest), 3, WIDTH), np.float32)
    edges[:, :, :12] = .25 * nodes[origin, None]
    edges[:, :, 12:24] = .25 * nodes[dest, None]
    p = rates[dest]
    intended, slip, damage, miss = p.transpose(2, 0, 1)
    if not blind:
        costs = hops[:, goal.astype(bool)]
        d = potential(costs, sites)
        gains = np.zeros(len(dest), np.float32)
        moved = sites.copy()
        for edge in np.flatnonzero(legal):
            i = edge // 3
            moved[i] = dest[edge]
            gains[edge] = d - potential(costs, moved)
            moved[i] = sites[i]
        # Uniform alternatives are a public geometric expectation, never
        # an observed future event. An unavailable alternative means no gain.
        count = np.repeat(legal.reshape(-1, 3).sum(1), 3)
        def alternative(value):
            return (np.repeat((value * legal).reshape(-1, 3).sum(1), 3) - value) / np.maximum(1, count-1)
        vacancy = goal * risk * (1-si)
        enter = vacancy[dest].astype(np.float32)
        leave = goal[origin] * risk[origin]
        alt = alternative(gains)
        expected = intended * gains[:, None] + slip * alt[:, None]
        refill = intended * enter[:, None] + slip * alternative(enter)[:, None]
        edges[:, :, 24] = d / 4
        edges[:, :, 25] = vacancy.sum()
        edges[:, :, 26] = np.count_nonzero(goal * (1-si)) / 5
        edges[:, :, 27] = gains[:, None] * .18
        edges[:, :, 28] = alt[:, None] * .08
        edges[:, :, 29] = expected
        edges[:, :, 30] = leave[:, None]
        edges[:, :, 31] = refill
        edges[:, :, 32] = (d - expected) / 4
        edges[:, :, 33] = (d == 1) * (intended * (gains[:, None] > 0) +
                                        slip * alternative((gains > 0).astype(float))[:, None])
        edges[:, :, 34] = ((d == 1) * .3)
        edges[:, :, 35] = (vacancy.sum() + leave[:, None] * (intended + slip) - refill)
    t, b = obs["budget"]
    edges[:, :, 36:40] = p * np.array([.18, .18, 3, .18], np.float32)
    edges[:, :, 40] = t / 18
    edges[:, :, 41] = b / 32
    edges[:, :, 42] = np.arange(1, 4) * .08
    edges[:, :, 43] = (b == np.arange(1, 4)) | (t == 1)
    edges[:, :, 44] = risk[dest, None] * .3
    edges[:, :, 45] = (intended + slip) / np.arange(1, 4) * .15
    edges[:, :, 46] = legal.reshape(-1,3).sum(1).repeat(3)[:, None] * .04
    edges[:, :, 47] = 1
    return edges.reshape(-1, WIDTH), mask


class Policy:
    def __init__(self, weights, blind=False):
        self.weights = weights
        self.blind = blind

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls([data[k] for k in ("w", "v", "out")], bool(data["blind"]))

    def decide(self, x, mask):
        w, v, out = self.weights
        h = np.maximum(x @ w, 0)
        q = np.maximum(h @ v, 0) @ out
        if not mask.any() or not np.isfinite(q).all():
            raise ValueError("No legal action or invalid scores")
        return int(np.where(mask, q.ravel(), -np.inf).argmax())

    def __call__(self, obs):
        return self.decide(*features(obs, self.blind))
