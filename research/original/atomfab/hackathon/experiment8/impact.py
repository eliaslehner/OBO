"""Prescribed recoils and a paired continuous-beam diagnostic on a Si pair."""
import json

import numpy as np

from experiment5.compat import prepare_md
from atomfab_gym.evaluation.beam_experiment import (BeamSetting, pair_exposure,
    prepare_impact, run_beam_scan, select_pair)
from atomfab_gym.evaluation.provenance import INTERACTING
from atomfab_gym.evaluation.recoil_library import reference_recoil
from atomfab_gym.physics.interacting_si import hazard_table, neighborhoods
from atomfab_gym.physics.literature_rates import normal_flux
from .mechanism import OUTPUT, PROBE, RING_A, START, TARGET, write_rows

RESET_SEED, SCAN_SEED = 88008, 88009
SHARED = 6
DWELL_S = .008
N = 8


def recoil(potential, control):
    """Keep the original reference microstate and track both nuclei by ID."""
    prepare_md()
    from atomfab_gym.environments.research import AtomicFabricationEnv

    cfg, goal, action = reference_recoil(potential, control=control)
    with AtomicFabricationEnv(cfg, goal) as env:
        _, start = env.reset(seed=RESET_SEED)
        pair = select_pair(env, carbon_atom=int(action[0]))
        info = env.step(action)[-1]
        trial = pair_exposure(info, pair, initial_info=start)
        xyz = np.stack([frame["unwrapped"] for frame in env.frames])
        displacement = np.linalg.norm(xyz - xyz[0], axis=2)
        forces = np.stack([frame["forces"] for frame in env.frames])
        series = {key: [frame[key] for frame in env.frames]
                  for key in ("time_fs", "potential_eV", "kinetic_eV")}
        return dict(potential=potential, control=control, **trial, **series,
                    si_displacement_A=displacement[:, pair[0]].tolist(),
                    carbon_displacement_A=displacement[:, pair[1]].tolist(),
                    max_displacement_A=displacement.max(axis=1).tolist(),
                    max_force_eV_A=np.linalg.norm(forces, axis=2).max(axis=1).tolist())


def check_template():
    """Verify the geometry assumed by the finite-state calculation."""
    prepare_md()
    from atomfab_gym.environments.research import AtomicFabricationEnv, FabricationConfig

    with AtomicFabricationEnv(FabricationConfig.literature()) as env:
        env.reset(seed=RESET_SEED)
        lat = env.lattice
        delta = lat.delta(env.md["positions"][lat.neighbors[START]] - lat.positions[START])
        np.testing.assert_allclose(delta, RING_A, atol=1e-5, rtol=0.)
        return delta.tolist()


def rate_scan(env):
    """Positive offsets move the beam away from the doubly owned carbon."""
    context = neighborhoods(env)
    if len(context[SHARED][0]) != 2 or list(context[TARGET][0]) != [START]:
        raise ValueError("Unexpected shared-carbon geometry")
    xyz, lat = env.md["positions"], env.lattice
    axis = lat.delta(xyz[TARGET] - xyz[SHARED])[:2]
    axis /= np.linalg.norm(axis)
    rows, settings = [], []
    for offset in np.linspace(-1., 1., 9):
        setting = BeamSetting(tuple(offset * axis), DWELL_S)
        if not env.is_relative_beam_action_legal(setting.action(TARGET)):
            raise ValueError("Offset is outside the RelativeBeam action space")
        focus = xyz[TARGET] + np.r_[setting.offset_A, 0.]
        flux = normal_flux(PROBE, xyz[[TARGET, SHARED]], focus, lat.box, lat.pbc)
        owners, ids, rates = hazard_table(env, focus, context)
        ex = rates[(ids == TARGET) & (owners == START), 0].sum()
        ko = rates[:, 1].sum()
        rows.append(dict(offset_A=offset, dx_A=setting.offset_A[0], dy_A=setting.offset_A[1],
                         target_flux_e_A2_s=flux[0], shared_flux_e_A2_s=flux[1],
                         target_ex_s=ex, shared_ko_s=rates[ids == SHARED, 1].sum(),
                         total_ko_s=ko, selectivity=ex/ko))
        settings.append(setting)
    return rows, settings


def scan():
    """Pair settings by scattering seed. Hold one 300 K velocity draw fixed.

    The rate and impact calculations share geometry and beam settings. The
    impact adapter samples screened scattering, without interaction factors.
    """
    prepare_md()
    from atomfab_gym.environments.research import (AtomicFabricationEnv,
        FabricationConfig, RelativeBeam, Specimen)
    from atomfab_gym.physics.atomic_motion import MotionConfig

    specimen = Specimen(si_sites=(START, 7))
    beam = RelativeBeam()
    cfg = FabricationConfig.literature(mode=INTERACTING, interaction_scenario="conservative",
                                      specimen=specimen, relative_beam=beam)
    with AtomicFabricationEnv(cfg) as env:
        env.reset(seed=RESET_SEED)
        rows, settings = rate_scan(env)
        xyz = env.initial["unwrapped"]
    impact = FabricationConfig(mode="impact_motion", specimen=specimen,
                               relative_beam=beam, probe=PROBE,
                               motion=MotionConfig(beam_keV=60., temperature_K=300.))
    prepared = prepare_impact(impact, seed=RESET_SEED)
    np.testing.assert_allclose(prepared.specimen.coordinates, xyz, rtol=0., atol=1e-8)
    points = run_beam_scan(prepared, settings, realizations=N, seed=SCAN_SEED,
                           pair=(START, TARGET))
    details = []
    seeds = [trial["seed"] for trial in points[0]["trials"]]
    for row, point in zip(rows, points, strict=True):
        trials = point["trials"]
        if [t["seed"] for t in trials] != seeds or any(t["status"] == "unsupported" for t in trials):
            raise ValueError("Unpaired or illegal beam settings")
        row.update(impact_n=N, impact_dwell_s=point["dwell_s"]["mean"],
                   impact_exchanges=point["exchange"]["events"],
                   exchange_classified=point["exchange"]["classified"],
                   impact_damage=point["damage"]["events"],
                   damage_classified=point["damage"]["classified"],
                   impact_recoils=sum(len(t["recoils"]) for t in trials))
        for t in trials:
            hits = t["struck_atom_ids"]
            details.append(dict(offset_A=row["offset_A"], seed=t["seed"], status=t["status"],
                                exchange=t["exchange"], damage=t["persistent_damage"],
                                recoils=len(t["recoils"]), target_struck=TARGET in hits,
                                shared_struck=SHARED in hits, incident_electrons=t["incident_electrons"],
                                md_time_fs=t["md_time_fs"]))
    write_rows("offset_scan.csv", rows)
    write_rows("offset_trials.csv", details)


def main():
    template = check_template()
    runs = [recoil(potential, control) for potential in ("tersoff", "erhart-albe")
            for control in (False, True)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = dict(reset_seed=RESET_SEED, ring_offsets_A=template, runs=runs)
    (OUTPUT / "recoil_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    scan()


if __name__ == "__main__":
    main()
