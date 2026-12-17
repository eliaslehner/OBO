"""First-event selectivity and exact dwell dynamics on a fixed single-Si template.

The chain re-centres the relaxed ring on each new Si site. It has no memory of
previous lattice distortions, no failed minimizations and no background damage.
The benchmark runs the full simulator separately.
"""
import csv

import numpy as np
from scipy.linalg import expm

from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.literature_rates import EFFECTIVE_FWHM_A, event_sections, site_hazards
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.simulation.training_transitions import FABRICATION_RATES, SENSITIVE_RATES
from . import OUT as OUTPUT

VOLTAGES = range(55, 61)
START, TARGET = 5, 4
PROBE = ScanningProbe(current_pA=35, dwell_s_per_unit=1, fwhm_A=EFFECTIVE_FWHM_A)
# Offsets of carbons (4, 6, 42) from ideal site 5 after a single-Si Tersoff
# reset. Rounded at 1e-8 Å. impact.py checks these against a fresh reset.
RING_A = np.array([[0., -1.58766604, .58892298],
                   [1.37068634, .79692280, .55965638],
                   [-1.37068634, .79692280, .55965638]])


def write_rows(name, rows):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cross_sections():
    rows = []
    for keV in VOLTAGES:
        ex, ko = event_sections(keV)
        rows.append(dict(keV=keV, exchange_A2=ex, knock_on_A2=ko, selectivity=ex/ko,
                         relative_time=event_sections(60)[0]/ex))
    return rows


def spillover():
    """Compare first exchange / any knock-on, keeping both and single branches."""
    lat = Lattice(4, 3)
    ring = lat.positions[START] + RING_A
    rows = []
    for keV in VOLTAGES:
        for dx in np.linspace(-1., 1., 41):
            focus = ring[0] + [dx, 0., 0.]
            ex, ko = site_hazards(PROBE, ring, focus, lat.box, lat.pbc, keV).T
            rows.append(dict(keV=keV, dx_A=round(dx, 2), aimed_ex_s=ex[0],
                             other_ex_s=ex[1:].sum(), total_ko_s=ko.sum(),
                             direct_selectivity=ex[0]/ko.sum(),
                             indirect_selectivity=ex[1:].sum()/ko.sum(),
                             best_single_indirect=ex[1:].max()/ko.sum(),
                             synth_both=FABRICATION_RATES.unintended[0]/FABRICATION_RATES.damage[0],
                             synth_sensitive=SENSITIVE_RATES.exchange[1]/SENSITIVE_RATES.damage[1]))
    return rows


def generator(keV=60):
    """Return a row generator on 48 registered sites and one absorbing knock-on."""
    lat = Lattice(4, 3)
    n = len(lat.ids)
    # Opposite sublattices invert the in-plane template. Neighbor ordering
    # varies with site ID, so match each periodic bond by its direction.
    centers = lat.positions[:, None, :]
    bonds = lat.delta(lat.positions[lat.neighbors] - centers)
    sign = np.where(lat.hops[START] % 2, -1, 1)[:, None, None]
    same = bonds[:, :, :2] * sign
    order = np.argmax(same @ same[START].T, axis=-1)
    offsets = RING_A[order]
    offsets[:, :, :2] *= sign
    rings = centers + offsets
    focus = rings[START, 0]
    rates = site_hazards(PROBE, rings.reshape(-1, 3), focus, lat.box, lat.pbc, keV)
    rates = rates.reshape(n, 3, 2)
    q = np.zeros((n + 1, n + 1))
    q[lat.ids[:, None], lat.neighbors] = rates[:, :, 0]
    q[:n, -1] = rates[:, :, 1].sum(axis=1)
    np.fill_diagonal(q, -q.sum(axis=1))
    return q


def dwell(q, dwell_s):
    """Full endpoint probabilities and first/second event path probabilities.

    p_back_jump counts paths whose first two events are START→TARGET→START,
    irrespective of any later events. p_multiple includes second-event damage.
    """
    endpoint = expm(q * dwell_s)[START]
    a = -q[START, START]
    first = q[START] * (-np.expm1(-a*dwell_s)/a)
    dest = np.flatnonzero(q[START, :-1] > 0)
    b = -q[dest, dest]
    # Integrate q_ij exp(-a u) exp(-b (t-u)) du for 0 <= u <= t.
    gap = abs(a - b)
    integral = np.divide(-np.expm1(-gap*dwell_s), gap,
                         out=np.full_like(gap, dwell_s), where=gap > 0)
    single = q[START, dest] * np.exp(-np.minimum(a, b)*dwell_s) * integral
    second = first[dest] - single
    back = second[dest == TARGET].item() * q[TARGET, START] / -q[TARGET, TARGET]
    exchanges = second @ (1 - q[dest, -1]/b)
    return dict(dwell_s=dwell_s, p_no_event=np.exp(-a*dwell_s),
                p_first_aimed=first[TARGET],
                p_first_other=first[dest[dest != TARGET]].sum(),
                p_first_ko=first[-1], p_at_target=endpoint[TARGET],
                p_at_origin=endpoint[START], p_knock_on=endpoint[-1],
                p_post_knock_on=endpoint[-1]-first[-1],
                p_multiple=second.sum(), p_multiple_exchanges=exchanges, p_back_jump=back)


def main():
    write_rows("cross_sections.csv", cross_sections())
    write_rows("spillover.csv", spillover())
    rows = []
    for keV in VOLTAGES:
        q = generator(keV)
        rows.extend(dict(keV=keV, **dwell(q, t)) for t in np.arange(.5, 15.1, .5))
    write_rows("dwell_ctmc.csv", rows)


if __name__ == "__main__":
    main()
