"""Paired inference on a crossed panel of frozen fits × independent scenarios."""
from dataclasses import dataclass

import numpy as np


BOOTSTRAP_SEED = 720570
DRAWS = 5_000
METRICS = ("completion_pct", "damage_pct", "exposure", "actions", "accuracy_pct")


def weights(n, stream, draws):
    """Include the empirical point estimate in row zero of each weight matrix."""
    rng = np.random.default_rng([BOOTSTRAP_SEED, stream])
    out = np.empty((draws + 1, n))
    out[0] = 1
    for i in range(1, draws + 1, 200):
        batch = out[i:i+200]
        batch[:] = rng.multinomial(n, np.full(n, 1 / n), size=len(batch))
    return out / n


def intervals(estimates):
    """Point and two-sided percentile limits. Omit undefined intervals."""
    result = {}
    for name, column in zip(METRICS, estimates.T, strict=True):
        result[name] = column[0]
        lo, hi = (np.percentile(column[1:], [2.5, 97.5])
                  if np.isfinite(column).all() else (np.nan, np.nan))
        result["low_" + name] = lo
        result["high_" + name] = hi
    return result


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


@dataclass
class Trials:
    """Each field has leading axes (ordered fit, scenario index)."""
    data: np.ndarray
    valid: np.ndarray
    reason: np.ndarray
    distance: np.ndarray

    def select(self, fits=slice(None), scenarios=slice(None)):
        return Trials(*(x[fits, scenarios] for x in
                        (self.data, self.valid, self.reason, self.distance)))

    def totals(self, displacement):
        solved = self.data[:, :, 0] > 0
        valid = self.data[self.valid]
        exposure, actions = self.data[solved, 2:4].T
        mean = lambda x: float(x.mean()) if x.size else np.nan
        return dict(
            fits=len(solved), scenarios=solved.shape[1], attempts=solved.size,
            valid=len(valid), invalid=solved.size-len(valid), complete=solved.sum(),
            damaged=(valid[:, 1] > 0).sum(),
            exposure_limit=np.count_nonzero(self.reason == "exposure_budget"),
            action_limit=np.count_nonzero(self.reason == "action_limit"),
            completion_pct=100 * solved.mean(),
            **{name: mean(values) for name, values in zip(METRICS[1:], valid[:, 1:].T, strict=True)},
            progress_pct=100 * mean(1 - self.distance[self.valid] / displacement),
            distance_per_action=mean(displacement / actions),
            distance_per_exposure=mean(displacement / exposure),
        )


class Bootstrap:
    """Use one scenario weight matrix per task and the same fit draws on every task."""

    def __init__(self, scenarios, fits, stream, draws=DRAWS):
        if stream < 1:
            raise ValueError("Stream zero is reserved for resampling model fits")
        self.scenarios = weights(scenarios, stream, draws)
        self.fits = weights(fits, 0, draws)

    def aggregate(self, data):
        """Average within scenario resamples, then across the selected fits."""
        n_fits, n_scenarios, features = data.shape
        if n_fits not in (1, self.fits.shape[1]) or n_scenarios != self.scenarios.shape[1]:
            raise ValueError("Panel axes disagree with the bootstrap design")
        per_fit = self.scenarios @ data.transpose(1, 0, 2).reshape(n_scenarios, -1)
        if n_fits == 1:  # fixed comparator, never counted as five independent fits
            return per_fit
        return np.einsum("ij,ijk->ik", self.fits, per_fit.reshape(-1, n_fits, features))

    def means(self, data, valid):
        # Completion is zero for failed and invalid trials. The other four
        # AtomFab metrics use the valid denominator, recomputed on each draw.
        if valid.all():
            return self.aggregate(data)
        values = data.copy()
        values[~valid, 1:] = 0
        estimates = self.aggregate(np.dstack((values, valid)))
        estimates[:, 1:-1] = ratio(estimates[:, 1:-1], estimates[:, -1:])
        return estimates[:, :-1]

    def pair(self, a, b, mean_a, mean_b):
        # A fixed baseline broadcasts across fits, a reward ablation pairs by seed.
        joint = a.valid & b.valid
        delta = a.data - b.data
        draws = (mean_a - mean_b if joint.all() else self.means(delta, joint))
        solved = (a.data[:, :, 0] > 0) & (b.data[:, :, 0] > 0)
        summary = dict(pairs=joint.size, paired_valid=joint.sum(),
                       wins=(delta[:, :, 0] > 0).sum(), losses=(delta[:, :, 0] < 0).sum(),
                       both_complete=solved.sum())
        # These are descriptive conditional costs. Rare overlaps (especially
        # against Random) may be absent from an entire resample.
        for i, key in enumerate(("exposure", "actions"), 2):
            x = delta[solved, i]
            summary["both_delta_" + key] = x.mean() if len(x) else np.nan
        return draws, summary
