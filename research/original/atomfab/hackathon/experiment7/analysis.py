"""Recount all attempts, check pairing and compare frozen AtomFab policies."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from atomfab_gym.environments.lattice import Lattice, matching_distance
from .analysis_stats import Bootstrap, DRAWS, METRICS, Trials, intervals, weights
from .design import OUT, SEEDS, VARIANTS, plans, training as training_targets, validation_plans


REFERENCES = ("random", "greedy", "dose_aware", "planner_two", "planner", "exp3", "exp6", "dp")
LEVELS = {"A": ("A1", "A2"), "B": ("B1", "B2"), "C": ("C1", "C2")}


def save(folder, name, rows):
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"No data for {name}")
    frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.8f", lineterminator="\n")


def unpack(frame, plan, nfits):
    """Keep invalid runs in the denominator of exact completion."""
    shape = nfits, plan.episodes
    valid, complete, damage = (frame[key].to_numpy(bool).reshape(shape)
                               for key in ("valid", "complete", "damage"))
    reason = frame.termination.to_numpy().reshape(shape)
    distance = frame.final_distance.to_numpy(float).reshape(shape)
    data = frame[["complete", "damage", "exposure", "actions", "accuracy_pct"]].to_numpy(float, copy=True)
    data = data.reshape(*shape, len(METRICS))
    data[:, :, :2] *= 100
    exposure, actions, accuracy = (data[:, :, i] for i in range(2, 5))
    normal = np.isin(reason, ["complete", "synthetic_damage", "exposure_budget", "action_limit"])
    if (np.any(complete != (reason == "complete")) or np.any(damage != (reason == "synthetic_damage"))
            or np.any(valid != normal) or np.any(complete != (valid & (distance == 0)))
            or np.any(complete != (valid & np.isclose(accuracy, 100)))
            or not np.isfinite(data).all() or np.any((accuracy < 0) | (accuracy > 100))
            or np.any(actions > plan.settings.actions) or np.any(exposure > plan.settings.exposure)
            or np.any(valid & ((actions < 1) | (exposure < actions) | (exposure > 3 * actions)))
            or np.any((reason == "action_limit") & (actions != plan.settings.actions))
            or np.any((reason == "exposure_budget") & (exposure != plan.settings.exposure))):
        raise ValueError(f"Inconsistent outcomes for {plan.structure.name}")
    return Trials(data, valid, reason, distance)


def read_case(rows, plan, fit_ids, used):
    n = plan.episodes
    if plan.backend != "hybrid" or plan.manual:
        raise ValueError("Expected randomized hybrid evaluation")
    if len(rows) != n * sum(map(len, fit_ids.values())) or set(rows.method) != set(fit_ids):
        raise ValueError(f"Incomplete panel for {plan.structure.name}")
    if (rows[["seed", "initial"]].isna().any().any()
            or not rows[["complete", "valid", "damage"]].isin([0, 1]).all().all()):
        raise ValueError("Missing or non-binary data")
    keys, panel = None, {}
    for method, seeds in fit_ids.items():
        group = rows.loc[rows.method == method].sort_values(["fit", "index"])
        if not np.array_equal(group.fit, np.repeat(sorted(seeds), n)):
            raise ValueError(f"Unexpected fits for {method}")
        paired = group[["index", "seed", "initial"]].to_numpy()
        if keys is None:
            keys = paired[:n]
            scenario_ids = set(keys[:, 1])
            if (not np.array_equal(keys[:, 0], np.arange(n)) or len(scenario_ids) != n
                    or used.intersection(scenario_ids)):
                raise ValueError("Missing or repeated scenario")
            used.update(scenario_ids)
        if not np.array_equal(paired, np.tile(keys, (len(seeds), 1))):
            raise ValueError(f"Unpaired seed or initial state for {method}")
        panel[method] = unpack(group, plan, len(seeds))
    starts = np.array([sorted(map(int, row.split())) for row in keys[:, 2]])
    return panel, starts


def geometry(plan, starts):
    design = plan.structure
    lattice = Lattice(design.nx, design.ny)
    target = list(design.target)
    graph = lattice.topology[target][:, target]
    groups, labels = connected_components(graph, directed=False)
    costs = lattice.target_distances(np.setdiff1d(lattice.ids, design.protected), target)
    unique = np.unique(starts, axis=0)
    for start in unique:
        if (len(set(start)) != len(target) or set(start).intersection(design.protected)
                or not set(start).issubset(lattice.ids)
                or matching_distance(costs, start) != plan.settings.displacement):
            raise ValueError("Start violates the declared task")
    sensitive = sorted(set(target).intersection(design.sensitive))
    occupied = np.isin(starts, target).sum(axis=1)
    missing = len(sensitive) - np.isin(starts, sensitive).sum(axis=1)
    info = dict(target=" ".join(map(str, target)), silicon_count=len(target),
                adjacent_si_pairs=graph.nnz // 2, connected_si_groups=groups,
                largest_si_group=np.bincount(labels).max(), sensitive_targets=len(sensitive),
                scenarios=len(starts), distinct_starts=len(unique),
                displacement=plan.settings.displacement,
                initial_accuracy_pct=100 * occupied.mean() / len(target),
                missing_sensitive_pct=100 * (missing > 0).mean())
    return info, {"occupied_targets": occupied, "missing_sensitive_targets": missing,
                  "site_11_occupied": (starts == 11).any(axis=1).astype(int)}


def thresholds(row):
    return dict(meets_targets=(row["completion_pct"] >= 85 and row["damage_pct"] < 10
                               and row["exposure"] <= 10),
                intervals_clear=(row["low_completion_pct"] >= 85 and row["high_damage_pct"] < 10
                                 and row["high_exposure"] <= 10))


def estimate(case, plan, panel, starts, fit_ids, pairs, tables, y_parts):
    stats, strata = geometry(plan, starts)
    tables["geometry"].append(dict(case=case, **stats))
    boot = Bootstrap(plan.episodes, max(map(len, fit_ids.values())), crc32(case.encode()))
    d = plan.settings.displacement
    means = {}
    for method, trials in panel.items():
        key = dict(case=case, method=method)
        estimate = means[method] = boot.means(trials.data, trials.valid)
        if case in ("original", "centered"):
            occupied = np.broadcast_to(strata["site_11_occupied"], trials.valid.shape)
            exact = trials.data[:, :, 0]
            p, occupied_wins = boot.aggregate(np.dstack((occupied, occupied * exact))).T
            y_parts[case, method] = (p, occupied_wins/p, (estimate[:, 0]-occupied_wins)/(1-p))
        summary = trials.totals(d)
        if not np.allclose(estimate[0], [summary[m] for m in METRICS], equal_nan=True):
            raise ValueError("Mismatch between direct count and bootstrap point estimate")
        # Keep the direct point estimate to avoid small dot-product errors at cutoffs.
        summary = {**intervals(estimate), **summary}
        tables["summary"].append(dict(**key, distinct_starts=stats["distinct_starts"],
                                      **summary, **thresholds(summary)))
        for i, fit in enumerate(sorted(fit_ids[method])):
            tables["per_fit"].append(dict(**key, fit=fit, **trials.select(slice(i, i+1)).totals(d)))
        for field, groups in strata.items():
            if field == "site_11_occupied" and 11 not in plan.structure.target:
                continue
            for value in np.unique(groups):
                subset = trials.select(scenarios=(groups == value))
                tables["starts"].append(dict(**key, stratum=field, value=value, **subset.totals(d)))

    effects = {}
    for a, b in pairs:
        draws, counts = boot.pair(panel[a], panel[b], means[a], means[b])
        effects[a, b] = draws
        tables["contrasts"].append(dict(case=case, method=a, reference=b, **counts, **intervals(draws)))
    return means, effects


def placement(y_parts):
    """Symmetric composition and within-stratum components of the Y placement gap."""
    for method in ("agent", *REFERENCES):
        p0, full0, empty0 = y_parts["original", method]
        p1, full1, empty1 = y_parts["centered", method]
        p = (p0 + p1) / 2
        mix = (p1-p0) * (full1 + full0 - empty1 - empty0) / 2
        within = p * (full1-full0) + (1-p) * (empty1-empty0)
        gap = (p1*full1 + (1-p1)*empty1) - (p0*full0 + (1-p0)*empty0)
        np.testing.assert_allclose(mix + within, gap, atol=1e-10)
        result = dict(method=method, original_occupied_pct=p0[0]*100, shifted_occupied_pct=p1[0]*100)
        for key, x in (("gap_pp", gap), ("mix_pp", mix), ("within_pp", within)):
            result[key] = x[0]
            result["low_" + key], result["high_" + key] = np.percentile(x[1:], [2.5, 97.5])
        yield result


def levels(cases, estimates, tables, validation):
    """Equal target weights. Preserve shared model draws in differences of differences."""
    groups = {"validation": tuple(cases)} if validation else LEVELS
    averages = {}
    for level, members in groups.items():
        absolute, paired = averages[level] = ({}, {})
        for i, destination in enumerate((absolute, paired)):
            for key in estimates[members[0]][i]:
                values = np.mean([estimates[case][i][key] for case in members], axis=0)
                destination[key] = values
                method, ref = key if i else (key, "")
                tables["levels"].append(dict(level=level, targets=len(members), method=method,
                                             reference=ref, **intervals(values)))
    for first, second in combinations(groups, 2):
        a, pa = averages[first]
        b, pb = averages[second]
        # Positive completion gaps mean the first group scored higher.
        for ref in ("", "dp", "exp6"):
            delta = a["agent"] - b["agent"] if not ref else pa["agent", ref] - pb["agent", ref]
            tables["gaps"].append(dict(first=first, second=second, adjusted_for=ref, **intervals(delta)))


def coverage(root, panel, starts, plan):
    """Distinguish repeated reset occupancies from repeated intermediate states on A."""
    powers = 1 << np.arange(24, dtype=np.int64)
    goal = powers[list(plan.structure.target)].sum()
    initial = powers[starts].sum(axis=1)
    for i, seed in enumerate(sorted(SEEDS)):
        with np.load(root / "buffers" / f"{seed}.npz", allow_pickle=False) as buffer:
            seen = buffer["si_at_site"] @ powers
            same = (buffer["target_si"][:, 0] @ powers) == goal
            reset = np.r_[True, buffer["done"][:-1]]
        if not same.any() or np.isin(initial, seen[reset]).any():
            raise ValueError(f"Incorrect A split for {seed}")
        repeated = np.isin(initial, seen[same])
        values = panel["agent"].data[i, :, 0]
        yield dict(case=plan.structure.name, fit=seed, scenarios=len(initial),
                   matched_any_reset=0, matched_any_decision=np.isin(initial, seen).sum(),
                   matched_same_goal_decision=repeated.sum(),
                   completion_seen_pct=values[repeated].mean() if repeated.any() else np.nan,
                   completion_unseen_pct=values[~repeated].mean() if not repeated.all() else np.nan)


def analyze(root, out, plans, seeds, used, validation=False):
    path = root / ("validation.csv.gz" if validation else "trials.csv.gz")
    rows = pd.read_csv(path, dtype={"seed": str})
    if set(rows.case) != set(plans):
        raise ValueError(f"Missing or unexpected target in {path}")
    if validation:
        fit_ids = {name: seeds for name in VARIANTS}
        pairs = [("combined", name) for name in VARIANTS if name != "combined"]
        # Isolate single additions, alongside the primary combined contrasts.
        pairs += [(name, "sparse") for name in ("distance", "damage", "dose")]
    else:
        fit_ids = {"agent": seeds, **{name: [0] for name in REFERENCES}}
        pairs = [("agent", name) for name in REFERENCES]
    tables, estimates, y_parts = defaultdict(list), {}, {}
    for case, plan in plans.items():
        panel, starts = read_case(rows.loc[rows.case == case], plan, fit_ids, used)
        estimates[case] = estimate(case, plan, panel, starts, fit_ids, pairs, tables, y_parts)
        if case in LEVELS["A"]:
            tables["coverage"].extend(coverage(root, panel, starts, plan))
    levels(plans, estimates, tables, validation)
    if not validation:
        tables["y_placement"].extend(placement(y_parts))
    for name, records in tables.items():
        save(out, ("validation_" if validation else "") + name, records)
    return estimates


def buffers(root):
    powers = 1 << np.arange(24, dtype=np.int64)
    targets = np.array([powers[list(t)].sum() for t, _ in training_targets()])
    for fit in SEEDS:
        with np.load(root / "buffers" / f"{fit}.npz", allow_pickle=False) as b:
            ids, done = b["index"], b["done"]
            reset = np.r_[True, done[:-1]]
            goals = b["target_si"][:, 0] @ powers
            starts = b["si_at_site"][reset] @ powers
            if not np.array_equal(goals, targets[ids]) or set(goals) != set(targets):
                raise ValueError(f"Unexpected buffer goals for {fit}")
            yield dict(fit=fit, goals=len(targets), resets=reset.sum(), ended=done.sum(),
                       distinct_starts=len(set(starts)), min_resets_per_goal=np.bincount(ids[reset]).min(),
                       actions=len(ids), exposure=b["dose"].sum(), success=b["success"].sum(),
                       damage=b["damage"].sum(), unstable=(b["event"] == "unstable").sum(),
                       accepted_swaps=np.isin(b["event"], ["exchange", "unintended"]).sum())


def check_probes(root, log):
    probes = pd.read_csv(root / "probes.csv.gz", dtype={"seed": str})
    keys = ["method", "fit", "updates"]
    expected = log.set_index(keys)
    training = probes.loc[probes.case == "training"]
    validation = probes.loc[probes.case != "training"]
    for frame, count in ((training, 50), (validation, 20)):
        if (len(frame) != count * len(log) or frame.duplicated(keys + ["case", "index"]).any()
                or not frame.groupby(keys).size().eq(count).all()):
            raise ValueError("Incomplete checkpoint probes")
    for fit, sample in training.groupby("fit"):
        with np.load(root / "buffers" / f"{fit}.npz", allow_pickle=False) as buffer:
            goals, first = np.unique(buffer["index"], return_index=True)
            roots = dict(zip(goals, map(str, buffer["root"][first]), strict=True))
            starts = dict(zip(goals, (" ".join(map(str, np.flatnonzero(x))) for x
                                      in buffer["si_at_site"][first]), strict=True))
        if not (sample.seed.eq(sample["index"].map(roots)) &
                sample.initial.eq(sample["index"].map(starts))).all():
            raise ValueError("Training probe was absent from collected starts")
    full = pd.read_csv(root / "validation.csv.gz", dtype={"seed": str})
    validation_keys = ["case", "method", "fit", "index"]
    panel = full[full["index"] < 5].set_index(validation_keys).drop(columns="inference_s")
    final = validation[validation.updates == log.updates.max()].set_index(validation_keys)
    pd.testing.assert_frame_equal(panel.sort_index(), final[panel.columns].sort_index())
    valid = validation[validation.valid == 1].groupby(keys)
    for key, series in (
        ("train_complete", training.groupby(keys).complete.mean()),
        ("validation_complete", validation.groupby(keys).complete.mean()),
        ("validation_damage", valid.damage.mean()),
        ("validation_exposure", valid.exposure.mean()),
    ):
        np.testing.assert_allclose(expected[key], series.reindex(expected.index))


def training(root, out):
    log = pd.read_csv(root / "training.csv").sort_values(["method", "fit", "updates"])
    fits = ["method", "fit"]
    checkpoints = ["method", "updates"]
    expected = pd.MultiIndex.from_product([VARIANTS, SEEDS, sorted(log.updates.unique())])
    if not log.set_index(fits + ["updates"]).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Missing or repeated training checkpoint")
    check_probes(root, log)
    for metric in ("train_complete", "validation_complete", "validation_damage"):
        if not log[metric].between(0, 1).all():
            raise ValueError(f"{metric} must be a fraction")
        log[metric + "_pct"] = log[metric] * 100
    metrics = ["loss", "train_complete_pct", "validation_complete_pct",
               "validation_damage_pct", "validation_exposure", "seconds"]
    curves = log.groupby(checkpoints)[metrics].agg(["mean", "min", "max"])
    curves.columns = ["_".join(column) for column in curves.columns]
    save(out, "learning", curves.reset_index())
    # Each time is shared by all variants, which run as one batch on the GPU.
    final = log.groupby(fits).tail(1)
    if (final.groupby("fit")[["steps", "collection_s"]].nunique() > 1).any().any():
        raise ValueError("Collection differs between rewards")
    costs = []
    for method, group in final.groupby("method"):
        start = log.loc[(log.method == method) & (log.updates == log.updates.min())]
        previous = log.loc[(log.method == method) & (log.updates < log.updates.max())]
        last = group.validation_complete_pct.mean()
        costs.append(dict(
            method=method, fits=len(group), steps_per_fit=group.steps.mean(),
            updates_per_fit=group.updates.mean(), mean_batch_s=group.seconds.mean(),
            shared_optimization_s=group.seconds.sum(), shared_collection_s=group.collection_s.sum(),
            first_train_pct=start.train_complete_pct.mean(),
            last_train_pct=group.train_complete_pct.mean(),
            first_validation_pct=start.validation_complete_pct.mean(), last_validation_pct=last,
            last_validation_change_pp=last - previous.groupby("fit").tail(1).validation_complete_pct.mean(),
            last_loss=group.loss.mean(),
        ))
    save(out, "training", costs)
    save(out, "buffers", list(buffers(root)))
    return final.loc[final.method == "combined"].sort_values("fit")


def train_gaps(out, final, estimates):
    """Conditional on the exact probes recorded during training."""
    model_draws = weights(len(final), 0, DRAWS)
    known = model_draws @ final.train_complete_pct.to_numpy()
    rows = []
    for key, members in LEVELS.items():
        test = np.mean([estimates[case][0]["agent"][:, 0] for case in members], axis=0)
        delta = known - test
        lo, hi = np.percentile(delta[1:], [2.5, 97.5])
        rows.append(dict(level=key, train_probe_pct=known[0], test_pct=test[0], gap_pp=delta[0],
                         low_gap_pp=lo, high_gap_pp=hi))
    save(out, "train_gaps", rows)


def inference(root, out):
    frame = pd.read_csv(root / "benchmark.csv")
    if not ((frame.decisions > 0) & (frame.seconds > 0)).all():
        raise ValueError("Invalid benchmark")
    totals = frame.groupby(["case", "method"])[["decisions", "seconds"]].sum().reset_index()
    totals["us_per_action"] = 1e6 * totals.seconds / totals.decisions
    totals["actions_per_s"] = totals.decisions / totals.seconds
    save(out, "inference", totals)


def run(root=OUT, validation_only=False):
    from . import analysis_plot

    out = root / "analysis"
    out.mkdir(exist_ok=True)
    used = set()
    final = training(root, out)
    analyze(root, out, validation_plans(), SEEDS, used, validation=True)
    analysis_plot.validation(out)
    if not validation_only:
        estimates = analyze(root, out, plans(), SEEDS, used)
        train_gaps(out, final, estimates)
        inference(root, out)
        analysis_plot.test(out)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    run(args.root, args.validation_only)
