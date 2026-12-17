"""Identify the hidden slip multiplier using ordinary one-unit probes."""
import numpy as np

from atomfab_gym import silicon_sites
from atomfab_gym.simulation.training_transitions import FABRICATION_RATES
from .environment import make_env

PROBES = 256
EVENTS = ("exchange", "unintended", "damage", "miss")
HIT = FABRICATION_RATES.exchange[0]
SLIP = FABRICATION_RATES.unintended[0]
DAMAGE = FABRICATION_RATES.damage[0]


def estimate(counts):
    """Uniform discrete prior. Hits and damage have the same likelihood at every f."""
    if set(counts) != set(EVENTS) or any(type(c) is not int or c < 0 for c in counts.values()):
        raise ValueError("Expected nonnegative integer counts for all four outcomes")
    if counts["unintended"] + counts["miss"] == 0:
        return .5
    grid = np.arange(101) / 100
    slip = grid * SLIP
    log_likelihood = counts["miss"] * np.log(1 - HIT - DAMAGE - slip)
    if counts["unintended"]:
        # A single unintended landing rules out f=0. Avoid evaluating log(0).
        log_likelihood[0] = -np.inf
        log_likelihood[1:] += counts["unintended"] * np.log(slip[1:])
    weights = np.exp(log_likelihood - log_likelihood.max())
    return float(weights @ grid / weights.sum())


def eligible(obs):
    """One action per ordinary focus with another legal landing for that Si."""
    legal = obs["action_mask"].reshape(-1, 3, 3)[:, :, 0].astype(bool)
    foci = obs["neighbors"][list(silicon_sites(obs))]
    ordinary = obs["site_rates"][foci, 0, 0] == np.float32(HIT)
    # A sensitive alternative is a valid landing. Only the focus must be ordinary.
    choices = legal & ordinary & (legal.sum(axis=1, keepdims=True) >= 2)
    return 3 * np.flatnonzero(choices)


def fit(factor, seed, *, backend="hybrid"):
    """Use independent start and action streams. Only the environment receives f."""
    starts, actions = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    counts = dict.fromkeys(EVENTS, 0)
    trace = []
    exposure = swaps = 0
    with make_env(factor, backend) as env:
        while exposure < PROBES:
            if len(trace) >= 4 * PROBES:
                raise RuntimeError("Too many resets without eligible probes")
            episode_seed = int(starts.integers(2**63, dtype=np.uint64))
            obs, _ = env.reset(seed=episode_seed)
            probes = []
            trace.append(dict(seed=episode_seed, probes=probes))
            while exposure < PROBES:
                choices = eligible(obs)
                if not choices.size:
                    break
                action = int(actions.choice(choices))
                obs, _, done, truncated, info = env.step(action)
                event = info["event"]
                if (info["backend"] != backend or event not in counts or info["protected_attempt"]
                        or not info["action_legal"] or info["step_exposure"] != 1):
                    raise RuntimeError(f"Invalid calibration probe at seed {episode_seed}")
                counts[event] += 1
                probes.append([action, event])
                exposure += info["step_exposure"]
                swaps += int(info["relaxation_fs"] > 0)
                if done or truncated:
                    break
    if backend == "hybrid" and swaps != counts["exchange"] + counts["unintended"]:
        raise RuntimeError("Missing or unexpected hybrid relaxation")
    return dict(seed=int(seed), backend=backend, counts=counts, estimate=estimate(counts),
                exposure=exposure, episodes=len(trace), md_swaps=swaps, trace=trace)
