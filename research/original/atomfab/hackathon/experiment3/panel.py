"""One official paired evaluation per panel. Planner trajectories link both panels."""
from time import perf_counter

from atomfab_gym.evaluation.policy import evaluate
from experiment2.policy import load_policies
from y_lab.contract import fixed_two, make_env, planner_two
from .design import OLD_SEEDS, SEEDS, read
from .policy import Controller, Graph, Rescue

BASELINES = ("planner", "random", "greedy", "dose_aware")
GROUPS = {
    "reach": [f"reach-{s}" for s in SEEDS],
    "economy": [f"economy-{s}" for s in SEEDS],
    "previous": [f"previous-{s}" for s in OLD_SEEDS],
    "rescue": [f"rescue-{s}" for s in OLD_SEEDS],
    **{k: [k] for k in ("public", "public_two", "planner_two", "fixed_two", *BASELINES)},
}
PRIMARY = {"reach": GROUPS["reach"][0], "controls": GROUPS["rescue"][0]}


def compile_panel(root, target, panel):
    # The graph uses only static public fields. The reset arrangement is discarded.
    with make_env(target) as env:
        obs, _ = env.reset(seed=SEEDS[0])
        graph = Graph(obs)
    policies = {"planner_two": planner_two}
    if panel == "reach":
        policies.update(public=Controller(graph), public_two=Controller(graph, fixed=True),
                        fixed_two=fixed_two)
    elif panel == "controls":
        for seed in OLD_SEEDS:
            path = root / target / f"previous-{seed}"
            policies[f"previous-{seed}"] = load_policies(path)["both"]
            policies[f"rescue-{seed}"] = Rescue(load_policies(path)["both"])
    else:
        raise ValueError(panel)
    name = "reach" if panel == "reach" else "economy"
    for seed in SEEDS:
        model = read(root / target / f"{seed}.json")
        if (model["target"], model["seed"]) != (target, seed):
            raise ValueError("Mismatched model")
        policies[f"{name}-{seed}"] = Controller(graph, model, economy=panel == "controls")
    return policies


def evaluate_panel(root, plan, target, panel, seed):
    start = perf_counter()
    policies = compile_panel(root, target, panel)
    seconds = perf_counter() - start
    primary = PRIMARY[panel]
    agent = policies.pop(primary)
    report = evaluate(plan, agent, seed=seed, comparators=policies,
                      baselines=BASELINES if panel == "reach" else (),
                      agent_description=f"Experiment 3 / policy = {primary}",
                      training=dict(target=target, panel=panel, primary=primary,
                                    model_seeds=list(SEEDS), previous_seeds=list(OLD_SEEDS)))
    report["compile_s"] = seconds
    report["memory"] = {
        label: dict(handoffs=p.handoffs, planner_calls=p.planner_calls)
        for label, p in {primary: agent, **policies}.items() if isinstance(p, Rescue)
    }
    return report


def named(report):
    name = report["training"]["primary"]
    return {name if k == "policy" else k: rows for k, rows in report["runs"].items()}


def validate(report, plan, seed):
    if (report["evaluation_seed"] != seed or report["declaration_sha256"] != plan.digest
            or report["declaration"]["backend"] != "hybrid"):
        raise ValueError("Different plan or evaluation seed")
    starts = None
    for name, rows in named(report).items():
        keys = [(r["episode_seed"], r["initial"], r["frames"][0]["sites_by_slot"]) for r in rows]
        if len(keys) != plan.episodes or len({k[0] for k in keys}) != plan.episodes:
            raise ValueError("Incorrect scenario count")
        if starts is None:
            starts = keys
        if starts != keys:
            raise ValueError(f"{name} has unpaired starts")
        for r in rows:
            m = r["metrics"]
            if not m["valid"] or m["invalid_actions"] or m["protected_violations"]:
                raise ValueError(f"Invalid trial for {name} on {r['episode_seed']}")
            if m["actions"] != len(r["frames"]) - 1 or m["exposure"] > plan.settings.exposure:
                raise ValueError("Invalid budget accounting")
    return starts


def merge(reach, controls, plan, seed):
    if validate(reach, plan, seed) != validate(controls, plan, seed):
        raise ValueError("The two panels received different scenarios")
    a, b = named(reach), named(controls)
    if a.keys() & b.keys() != {"planner_two"}:
        raise ValueError("Unexpected overlap")
    for x, y in zip(a["planner_two"], b["planner_two"], strict=True):
        if x["frames"] != y["frames"]:
            raise ValueError("Planner frames changed across panels")
    if set(a) | set(b) != {name for labels in GROUPS.values() for name in labels}:
        raise ValueError("Missing or unexpected agent")
    return {**a, **b}
