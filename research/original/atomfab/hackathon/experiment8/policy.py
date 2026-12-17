"""Visible-state planning and a shared per-action Double Q network."""
from functools import lru_cache
from itertools import permutations, combinations

import numpy as np
from scipy.linalg import expm
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.interacting_si import _factors
from atomfab_gym.physics.literature_rates import EFFECTIVE_FWHM_A, event_sections
from atomfab_gym.physics.beam_model import ELEMENTARY_CHARGE_C

DWELLS = (1, 5, 10)
KINDS = ("isolated", "nearby", "shared", "adjacent", "compact_three")
N_FEATURES = 26


@lru_cache(None)
def geometry(n):
    """The two public compact specimen sizes. Reject unfamiliar graphs."""
    return Lattice(*{48: (4, 3), 96: (6, 4)}[n])


@lru_cache(32768)
def distance(n, sites, goal):
    hops = geometry(n).hops
    return min(sum(int(hops[a, b]) for a, b in zip(sites, perm)) for perm in permutations(goal))


def occupancy(obs):
    return tuple(np.flatnonzero(obs["si_at_site"]).tolist())


def target(obs):
    return tuple(np.flatnonzero(obs["target_si"]).tolist())


def move(sites, a, b):
    return tuple(sorted(b if s == a else s for s in sites))


@lru_cache(8192)
def rings(n, sites):
    """Reconstruct carbon channels and their owner sets from the public graph."""
    lat = geometry(n)
    pairs = [lat.hops[a, b] for a, b in combinations(sites, 2)]
    compact = len(sites) == 3 and max(pairs) <= 3
    channels = {}
    for a in sites:
        for b in lat.neighbors[a]:
            if b not in sites:
                channels.setdefault(int(b), []).append(a)
    out = {}
    for b, owners in channels.items():
        d = min(lat.hops[a, c] for a in owners for c in sites if a != c)
        kind = ("compact_three" if compact else "shared" if len(owners) > 1 else
                "adjacent" if d == 1 else "shared" if d == 2 else "nearby" if d <= 4 else "isolated")
        out[b] = (owners, kind)
    return out


@lru_cache(None)
def intensities(n, kev):
    lat = geometry(n)
    delta = lat.delta(lat.positions[:, None] - lat.positions)
    var = EFFECTIVE_FWHM_A**2 / (8 * np.log(2))
    flux = 35e-12 / ELEMENTARY_CHARGE_C / (2 * np.pi * var)
    return flux * np.exp(-np.sum(delta**2, axis=-1) / (2 * var))[:, :, None] * event_sections(kev)


def rates(n, sites, focus, kev, prior):
    """Minimum-image Gaussian on ideal sites, with one KO channel per carbon."""
    exchange, loss = {}, 0.
    table = intensities(n, kev)[focus]
    for b, (owners, kind) in rings(n, sites).items():
        ex, ko = table[b]
        fx, fk = _factors()[prior, kind]
        scale = min(1., (ex + ko) / (ex * fx + ko * fk))
        loss += ko * fk * scale
        for a in owners:
            exchange[a, b] = ex * fx * scale / len(owners)
    return exchange, loss


@lru_cache(32768)
def outcomes(n, sites, src, dest, kev, prior):
    """States: initial, aimed, other, back, onward, direct loss, subsequent loss."""
    steps, ko = rates(n, sites, dest, kev, prior)
    after = move(sites, src, dest)
    following, post_ko = rates(n, after, dest, kev, prior)
    q = np.zeros((7, 7))
    q[0, 1] = steps[src, dest]
    q[0, 2] = sum(steps.values()) - q[0, 1]
    q[0, 5] = ko
    q[1, 3] = following[dest, src]
    q[1, 4] = sum(following.values()) - q[1, 3]
    q[1, 6] = post_ko
    q[0, 0], q[1, 1] = -q.sum(1)[:2]
    return np.array([expm(q * dt)[0] for dt in DWELLS]), steps


@lru_cache(8192)
def candidates(n, sites, goal, locked, kev, prior):
    d0 = distance(n, sites, goal)
    data = {}
    for b, (owners, kind) in rings(n, sites).items():
        if b in locked:
            continue
        for a in owners:
            after = move(sites, a, b)
            d1 = distance(n, after, goal)
            next_kind = rings(n, after)[a][1]
            p, channels = outcomes(n, sites, a, b, kev, prior)
            stay, hit, other, back, onward, ko, post = p.T
            spill = sum(v for key, v in channels.items() if key != (a, b))
            delta = sum(v * (d0 - distance(n, move(sites, *key), goal))
                        for key, v in channels.items() if key != (a, b) and key[1] not in locked)
            danger = next_kind in ("shared", "adjacent", "compact_three") and d1 > 1
            gain = hit * (d0 - d1 + .45 * (d1 == 0) - .18 * danger)
            gain += other * delta / max(1e-30, spill)
            gain -= (.65 * back + .25 * onward + (d0 + 1.) * (ko + post) + post)
            x = np.zeros((3, N_FEATURES), np.float32)
            x[:, :5] = [d0/8, d0-d1, d1 == 0, danger, channels[a, b] / sum(channels.values())]
            x[:, 5 + KINDS.index(kind)] = 1
            x[:, 10 + KINDS.index(next_kind)] = 1
            x[:, 15:22] = p
            x[:, 22] = np.array(DWELLS)/10
            data[a, b] = (x, gain)
    return data


def features(obs, mask, limits, kev=60, prior="conservative"):
    """Return legal action IDs, invariant features and planner utilities."""
    sites, goal = occupancy(obs), target(obs)
    n = len(obs["si_at_site"])
    locked = tuple(np.flatnonzero(obs["protected"]).tolist())
    entries = candidates(n, sites, goal, locked, kev, prior)
    steps, seconds = obs["budget"][:2]
    cost = seconds / max(steps, 1)
    ids = np.flatnonzero(mask)
    if not len(ids):
        raise ValueError("No legal action")
    x = np.empty((len(ids), N_FEATURES), np.float32)
    score = np.empty(len(ids))
    ordered = sorted(sites, key=obs["atom_at_site"].__getitem__)
    for i, index in enumerate(ids):
        slot, level = divmod(int(index), 3)
        a = ordered[slot // 3]
        b = int(obs["neighbors"][a, slot % 3])
        rows, gain = entries[a, b]
        x[i] = rows[level]
        score[i] = gain[level] / max(DWELLS[level], cost)
    x[:, 23:] = (steps / limits[0], seconds / limits[1], min(cost, 10) / 10)
    return ids, x, score


class Network:
    """One MLP for every legal action, independent of atom labels and action count."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.params = []
        for m, n in [(N_FEATURES, 32), (32, 32), (32, 1)]:
            self.params.extend([(rng.normal(size=(m, n)) * np.sqrt(1 / m)).astype(np.float32),
                                np.zeros(n, np.float32)])

    def forward(self, x):
        a, b, c, d, e, f = self.params
        h = np.maximum(0, x @ a + b)
        k = np.maximum(0, h @ c + d)
        return h, k, (k @ e + f)[..., 0]

    def __call__(self, x):
        return self.forward(x)[-1]

    def save(self, path):
        np.savez(path, *self.params)

    @classmethod
    def load(cls, path):
        obj = cls(0)
        with np.load(path, allow_pickle=False) as data:
            for i, p in enumerate(obj.params):
                value = data[f"arr_{i}"]
                if p.shape != value.shape or not np.isfinite(value).all():
                    raise ValueError("Invalid checkpoint")
                p[:] = value
        return obj
