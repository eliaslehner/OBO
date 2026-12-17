"""Recount archived outcomes. No training or simulator episodes are run here."""
import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from prepare import BASE, SUBMISSION, prepare, read


def require(condition, message):
    if not condition:
        raise ValueError(message)


def placement():
    from experiment6 import analysis, run
    from experiment5.design import digest

    root = run.OUTPUT
    draw = read(root / "holdout.json")
    require(digest(root / "freeze.json") == draw["freeze_sha256"], "Y freeze")
    series = run.seeds(draw["seed"], run.N)
    require(len(set(series)) == run.N and not run.excluded().intersection(series), "Y seeds")
    frozen = read(root / "freeze.json")
    rows = []
    for case in run.CASES:
        # The study used one seed series across placements. Starts can change.
        require(run.declaration(case, "hybrid").digest == frozen["inputs"]["plans"][case], case)

        def records():
            for i in range(0, run.N, run.BLOCK):
                with gzip.open(run.filename(root, case, i)) as file:
                    for seed, line in zip(series[i:i+run.BLOCK], file, strict=True):
                        yield seed, json.loads(line)

        starts, values = analysis.paired_data(records(), case)
        occupied = (starts == 11).any(axis=1)
        for j, method in enumerate(run.LABELS):
            for stratum, mask in (("all", np.ones(run.N, bool)), ("occupied", occupied), ("empty", ~occupied)):
                stats = analysis.describe(starts[mask], values[mask, j])
                rows.append(dict(case=case, method=method, initial_11=stratum,
                                 **{k: stats[k] for k in ("trials", "starts", "complete", "damage", *analysis.METRICS)}))
    table = pd.DataFrame(rows)
    for name, subset in [("summary", table.initial_11 == "all"), ("site11", table.initial_11 != "all")]:
        original = pd.read_csv(root / f"{name}.csv")
        pd.testing.assert_frame_equal(table[subset][original.columns.intersection(table.columns, sort=False)].reset_index(drop=True),
                                      original[original.columns.intersection(table.columns, sort=False)], atol=5e-9, rtol=0)
    return table


def submission(rows, root):
    """Match the package to the broader study by per-trial keys and outcomes."""
    from experiment7.evaluate import trial, FIELDS

    with ZipFile(SUBMISSION / "fabrication.zip") as bundle:
        report = json.loads(bundle.read("report.json"))
    require(root == report["evaluation_seed"], "C1 root")
    require(set(report["runs"]) == {"policy", "random", "greedy", "dose_aware"}, "C1 panel")
    for label, episodes in report["runs"].items():
        method, fit = ("agent", 7103) if label == "policy" else (label, 0)
        sample = rows[(rows.method == method) & (rows.fit == fit)].sort_values("index")
        require(len(sample) == 4000, label)
        for i, (episode, expected) in enumerate(zip(episodes, sample.itertuples(index=False), strict=True)):
            actual = trial("C1", method, fit, i, episode)
            for key, value in zip(FIELDS, actual, strict=True):
                if key != "inference_s" and getattr(expected, key) != (str(value) if key == "seed" else value):
                    raise ValueError(f"{label} scenario {i+1}, field {key}, seed {expected.seed}")


def contrast(panel):
    """Additional analysis for the single, fixed demonstration fit."""
    from zlib import crc32
    from experiment7.analysis_stats import Bootstrap, intervals

    controller = panel["agent"].select(slice(0, 1))
    bootstrap = Bootstrap(controller.valid.shape[1], 1, crc32(b"C1"))
    mean = bootstrap.means(controller.data, controller.valid)
    rows = []
    for name in ("random", "greedy", "dose_aware", "exp6"):
        baseline = panel[name]
        ref = bootstrap.means(baseline.data, baseline.valid)
        draws, counts = bootstrap.pair(controller, baseline, mean, ref)
        rows.append(dict(case="C1", fit=7103, reference=name, **counts, **intervals(draws)))
    return pd.DataFrame(rows)


def transfer():
    from experiment7 import analysis, design, evaluate

    roots = evaluate.draw()  # Original code checks the full freeze and exclusion chain.
    folder = design.OUT
    split = read(folder / "split.json")
    trained = [(tuple(x["sites"]), x["displacement"]) for x in split["train"]]
    require(len(trained) == 50 and trained == design.training(), "Training goals")
    require(design.SEEDS[0] == 7103, "Submission fit must come first")
    require(set(t for t, d in trained) & set(design.TARGETS.values()) ==
            {design.TARGETS["A1"], design.TARGETS["A2"]}, "Reserved targets")
    analysis.training(folder, folder / "analysis")  # Check probes and all five buffers in scratch.
    counts = list(analysis.buffers(folder))
    require(all(r["actions"] == 8192 and r["goals"] == 50 for r in counts), "Replay buffers")
    used = set()
    for fit in design.SEEDS:
        with np.load(folder / f"buffers/{fit}.npz", allow_pickle=False) as b:
            used.update(map(str, b["root"]))
            require(b["action_mask"][np.arange(len(b["action"])), b["action"]].all(), "Illegal training action")
            np.testing.assert_array_equal(b["target_si"], b["next_target_si"])
            np.testing.assert_array_equal(b["relaxation_fs"], np.isin(b["event"], ["exchange", "unintended"]))
    validation, transfer = [], []
    for valid, target_plans in [(True, design.validation_plans()), (False, design.plans())]:
        data = pd.read_csv(folder / ("validation.csv.gz" if valid else "trials.csv.gz"), dtype={"seed": str})
        require(set(data.case) == set(target_plans), "Test plan names")
        ids = ({name: design.SEEDS for name in design.VARIANTS} if valid else
               {"agent": design.SEEDS, **{name: [0] for name in analysis.REFERENCES}})
        for case, plan in target_plans.items():
            sample = data[data.case == case]
            panel, starts = analysis.read_case(sample, plan, ids, used)
            expected = evaluate.val_seeds(case) if valid else design.seeds(roots[case], plan.episodes)
            require(sample.sort_values("index").drop_duplicates("index").seed.tolist() ==
                    list(map(str, expected)), f"{case} seed order")
            if case == "C1":
                submission(sample, roots[case])
                paired = contrast(panel)
            for method, trials in panel.items():
                for index, fit in enumerate(ids[method]):
                    selected = trials.select(slice(index, index+1))
                    stats = selected.totals(plan.settings.displacement)
                    row = dict(case=case, method=method, fit=fit, starts=len(np.unique(starts, axis=0)),
                               **{k: stats[k] for k in ("attempts", "invalid", "complete", "damaged", *analysis.METRICS)})
                    (validation if valid else transfer).append(row)
    result = pd.DataFrame(transfer)
    # Validation weights each of four goals equally. Non-completion metrics use valid attempts.
    val = pd.DataFrame(validation)
    totals = val.groupby(["case", "method"])[["attempts", "invalid", "complete"]].sum()
    for name in analysis.METRICS:
        weight = val.attempts if name == "completion_pct" else val.attempts - val.invalid
        totals[name] = (val[name] * weight).groupby([val.case, val.method]).sum() / (
            totals.attempts if name == "completion_pct" else totals.attempts - totals.invalid)
    summary = totals.groupby("method")[list(analysis.METRICS)].mean()
    archive = pd.read_csv(folder / "analysis/validation_levels.csv").set_index("method")
    expected = archive.loc[archive.reference.isna(), list(analysis.METRICS)]
    pd.testing.assert_frame_equal(summary.sort_index(), expected.sort_index(), atol=5e-9, rtol=0)
    return result, summary.reset_index(), val, paired


def physical():
    from experiment8 import analysis, run, train

    draw = run.draw()  # Includes development, earlier experiments and superseded seeds.
    selection = read(run.OUT / "selection.json")
    require(selection["inputs"] == train.training_hash(), "Physical training hashes")
    valid = pd.read_csv(run.OUT / "validation.csv")
    fits = valid[valid.method == "phys_rl"]
    require(set(fits.prior) == {"conservative"}, "Unexpected learned prior")
    for fit in run.SEEDS:
        scores = fits[fits.fit == fit].groupby("updates").reward.mean()
        require(scores.idxmax() == selection["models"][str(fit)]["selected"], f"Selected checkpoint {fit}")
        run.model(fit)
    require(run.feature_prior("phys_rl", selection["prior"]) == "conservative", "Physical correction")
    for key, sha in read(run.OUT / "digests.json").items():
        path = run.OUT / key
        if path.is_file():
            require(run.sha(path) == sha, key)
    rows = analysis.read_trials()
    for key, group in rows.groupby(["panel", "task", "variant", "scenario"]):
        ordered = group.sort_values("index").drop_duplicates("index")
        require(ordered.seed.tolist() == list(map(str, draw[key])), str(key))
    primary = rows[rows.panel == "primary"]
    require(len(primary) == 21600 and primary.seed.nunique() == 1800 and len(rows) == 25600, "Physical panel")
    original = run.OUT / "initial"
    require(run.sha(original / "trials.csv.gz") == read(original / "digests.json")["trials.csv.gz"], "Old trials")
    old = analysis.read_trials(original)
    require(set(old.seed).isdisjoint(rows.seed), "Reused superseded seed")

    def summarize(panel):
        summary = []
        groups = [(("all", -1), panel), *panel.groupby(["task", "variant"])]
        for (task, variant), data in groups:
            for method, records in data.groupby("method"):
                subsets = list(records.groupby("fit"))
                if method == "phys_rl":
                    subsets.append((-1, records))
                for fit, group in subsets:
                    summary.append(dict(task=task, variant=variant, method=method, fit=fit,
                                        scenarios=group.seed.nunique(), trials=len(group),
                                        **group[analysis.METRICS + ["steps"]].mean().to_dict()))
        return pd.DataFrame(summary).round({"electrons": 2}).rename(columns={"damage_pct": "knock_on_pct"})

    return summarize(primary), summarize(old[old.panel == "primary"])


def audit(write=False):
    if not __debug__:
        raise RuntimeError("Run without -O so the original checks remain active")
    with TemporaryDirectory() as temp:
        prepare(Path(temp) / "study")
        print("Source hashes, models and script inputs verified", flush=True)
        tables = {"placement": placement()}
        print("Recounted 24,000 Y trials from frames", flush=True)
        tables["transfer"], tables["validation"], tables["validation_fits"], tables["paired"] = transfer()
        print("Checked 429,000 transfer and 12,000 validation trials, including 16,000 ZIP matches", flush=True)
        tables["physical"], tables["superseded"] = physical()
        print("Checked 25,600 corrected physical trials plus the superseded panel", flush=True)
        for name, frame in tables.items():
            dest = BASE / "tables" / f"{name}.csv"
            data = frame.to_csv(index=False, float_format="%.8f", lineterminator="\n").encode()
            if write:
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(data)
            require(data == dest.read_bytes(), name)
        print("All seven tables match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate research/tables after checking the inputs")
    audit(parser.parse_args().write)
