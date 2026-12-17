"""Report equal-weighted fits and paired bootstrap intervals over environment scenarios."""
import argparse
import csv

import numpy as np

from .design import DEV_SEED, MODELS, RUN, SEEDS, TARGETS, read
from .panel import GROUPS
from .run import HOLDOUT, load_pair

CONTRASTS = [
    ("reach", "planner_two"), ("reach", "planner"), ("reach", "public"),
    ("public", "planner_two"), ("public_two", "planner_two"), ("public", "public_two"),
    ("economy", "planner_two"), ("economy", "planner"), ("economy", "reach"),
    ("rescue", "previous"), ("rescue", "planner_two"), ("previous", "planner_two"),
    ("planner", "planner_two"),
]


def trial(row):
    """Actual site assignments distinguish successful landings from requested moves."""
    m = row["metrics"]
    frames = row["frames"]
    sites = [f["sites"] for f in frames]
    returns = sum(a == c and a != b for a, b, c in zip(sites, sites[1:], sites[2:]))
    filled = 11 in row["initial"]
    entries = [f["event"] for prev, f in zip(sites, frames[1:])
               if 11 not in prev and 11 in f["sites"]]
    success = bool(m["exact_completion"])
    if success and not filled and not entries:
        raise ValueError("Completion without filling site 11")
    return dict(complete=int(success), damage=int(m["damage_events"] > 0),
                budget=int(m["termination"] == "exposure_budget"),
                action_limit=int(m["termination"] == "action_limit"),
                accuracy=m["accuracy_pct"], exposure=m["exposure"], actions=m["actions"],
                occupied=int(filled), vacated=int(filled and any(11 not in s for s in sites)),
                empty_complete=int(not filled and success),
                indirect_complete=int(not filled and success and entries[-1] == "unintended"),
                direct_attempts=sum(f["focus"] == 11 for f in frames[1:]),
                dose_one=sum(f["step_exposure"] == 1 for f in frames[1:]),
                repeated=int(returns >= 2))


def arrays(rows):
    by_trial = [trial(r) for r in rows]
    return {k: np.array([v[k] for v in by_trial]) for k in by_trial[0]}


def describe(values):
    totals = {k: int(v.sum()) for k, v in values.items() if k not in ("accuracy", "actions", "exposure")}
    n = values["complete"].size
    if sum(totals[k] for k in ("complete", "damage", "budget", "action_limit")) != n:
        raise ValueError("Terminal counts do not account for all trials")
    return dict(trials=n, completion_pct=100 * totals["complete"] / n,
                accuracy_pct=values["accuracy"].mean(), damage_pct=100 * totals["damage"] / n,
                actions=values["actions"].mean(), exposure=values["exposure"].mean(), **totals)


def weights(n):
    """Each row gives the counts of n draws with replacement, divided by n."""
    rng = np.random.default_rng(9182)
    return rng.multinomial(n, np.full(n, 1 / n), size=10_000) / n


def contrast(a, b, draws):
    # A deterministic reference is broadcast across fits. The resampling unit
    # remains the environment seed, including when both sides have five fits.
    differences = a["complete"] - b["complete"]
    result = dict(wins=int((differences == 1).sum()), losses=int((differences == -1).sum()))
    for key, suffix, scale in (("complete", "pp", 100), ("damage", "damage_pp", 100),
                               ("exposure", "exposure", 1), ("actions", "actions", 1)):
        effect = scale * (a[key] - b[key]).mean(axis=0)
        low, high = np.percentile(draws @ effect, [2.5, 97.5])
        result.update({f"delta_{suffix}": effect.mean(),
                       f"low_{suffix}": low, f"high_{suffix}": high})
    joint = (a["complete"] == 1) & (b["complete"] == 1)
    result["joint"] = int(joint.sum())
    for k in ("exposure", "actions"):
        result[f"joint_delta_{k}"] = (a[k] - b[k])[joint].mean() if joint.any() else None
    return result


def summarize(target, rows, memory):
    panel = {}
    detail, summary, comparisons = [], [], []
    starts = rows["planner_two"]
    n = len(starts)
    distinct = len({tuple(e["initial"]) for e in starts})
    draws = weights(n)
    for name, labels in GROUPS.items():
        fits = []
        for label in labels:
            values = arrays(rows[label])
            fits.append(values)
            stats = memory.get(label, {})
            detail.append(dict(target=target, agent=label, **describe(values),
                               handoffs=stats.get("handoffs", 0), planner_calls=stats.get("planner_calls", 0)))
        panel[name] = {k: np.stack([r[k] for r in fits]) for k in fits[0]}
        summary.append(dict(target=target, method=name, fits=len(fits), episodes=n,
                            starts=distinct, **describe(panel[name])))
    for name, ref in CONTRASTS:
        comparisons.append(dict(target=target, method=name, reference=ref,
                                **contrast(panel[name], panel[ref], draws)))
    return summary, detail, comparisons


def save(name, rows):
    with (RUN / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def training():
    rows = []
    for t in TARGETS:
        for s in SEEDS:
            model = read(MODELS / t / f"{s}.json")
            kept = np.array(model["counts"]).sum()
            rows.append(dict(target=t, seed=s, steps=model["steps"], md_swaps=model["md_swaps"],
                             episodes=model["episodes"], exploration_successes=model["successes"],
                             fitted=kept, excluded=model["excluded"]))
    save("training.csv", rows)


def tables(stage):
    seed = DEV_SEED if stage == "dev" else read(HOLDOUT)["seed"]
    blocks = [[], [], []]
    for target in TARGETS:
        for dest, rows in zip(blocks, summarize(target, *load_pair(target, stage, seed)), strict=True):
            dest.extend(rows)
    for kind, rows in zip(("summary", "per_fit", "contrasts"), blocks, strict=True):
        save(f"{stage}_{kind}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "final"))
    training()
    tables(parser.parse_args().stage)
