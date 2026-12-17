"""Static, offline figures from the tabulated results of experiment 7."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from atomfab_gym.environments.lattice import Lattice
from .design import TARGETS


INK, MUTED, RULE = "#143449", "#496576", "#d9e3e7"
TEAL, ORANGE, PURPLE = "#006b65", "#b04714", "#605391"
METHODS = {"agent": "Graph agent", "exp6": "Exp. 6", "exp3": "Exp. 3", "dp": "DP",
           "planner_two": "Planner, dose 2", "planner": "Stock planner",
           "dose_aware": "Dose-aware", "greedy": "Greedy", "random": "Random"}
VARIANT = {"sparse": "Success", "distance": "+ Distance", "damage": "+ Damage",
           "dose": "+ Dose", "combined": "Combined", "blind": "Combined, blind"}
LABELS = {"original": "Original Y", "centered": "Shifted Y", "trimer": "Trimer", "ring": "Ring"}
METRICS = ("completion_pct", "damage_pct", "exposure")


def page(title, subtitle, note, height=7.6):
    fig = Figure(figsize=(13, height), facecolor="white")
    fig.text(.035, 1-.54/height, title, size=20, weight="bold", color=INK)
    fig.text(.036, 1-.89/height, subtitle, size=11, color=MUTED)
    fig.text(.036, .21/height, note, size=10, color=MUTED)
    return fig


def clean(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
    ax.set_axisbelow(True)


def horizontal(ax, title, n, xlim=None, threshold=0, percent=False):
    clean(ax)
    ax.set_ylim(n-.36, -.64)
    ax.set_yticks([])
    ax.set_title(title, fontsize=11, weight="bold", color=INK, loc="left", pad=12)
    ax.grid(axis="x", color=RULE, lw=.8)
    if threshold is not None:
        ax.axvline(threshold, color=MUTED, lw=1, ls="--")
    if xlim:
        ax.set_xlim(xlim)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    if percent:
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))


def marker(ax, row, key, y, color, shape="o", size=5.5):
    ax.plot([row["low_" + key], row["high_" + key]], [y, y],
            lw=2, color=color, solid_capstyle="round")
    ax.plot(row[key], y, color=color, marker=shape, ms=size, ls="none")


def label(ax, x, y, text, color=MUTED, bold=False, align="left"):
    ax.text(x, y, text, ha=align, va="center", color=color, size=10.4,
            weight="bold" if bold else "regular", transform=ax.get_yaxis_transform())


def legend(fig, items, y, x=.035):
    handles = [Line2D([], [], color=col, marker=m, ms=6, lw=0, label=title)
               for title, col, m in items]
    fig.legend(handles=handles, frameon=False, loc="center left", labelcolor=INK, fontsize=10.5,
               bbox_to_anchor=(x, y), ncols=len(handles), handletextpad=.2, borderaxespad=0)


def generalization(absolute, contrasts):
    fig = page("Exact completion on each held-out task",
               "Experiment 7    /    Five fits of one shared policy    /    4,000 scenarios per target, 500 per size transfer",
               "Bars show 95% bootstrap intervals. The right panel subtracts DP on the same scenarios. "
               "The two Y placements have different starts.", 8.6)
    legend(fig, [("Graph agent", TEAL, "o"), ("Experiment 6", ORANGE, "D"),
                 ("DP, completion objective", PURPLE, "s")], .845)
    left = fig.add_axes([.256, .12, .345, .64])
    right = fig.add_axes([.665, .12, .232, .64])
    horizontal(left, "Exact builds", 10, (-2, 102), 85, True)
    horizontal(right, "Agent − DP (percentage points)", 10)
    right.margins(x=.08)
    families = ("New starts", "New placements", "New shapes", "Y placement", "Size transfer")
    for y, case in enumerate(TARGETS):
        if y % 2 == 0:
            label(left, -.634, y+.5, families[y//2], INK, True)
            if y:
                for ax in (left, right):
                    ax.axhline(y-.5, color=RULE, lw=1)
        label(left, -.056, y, LABELS.get(case, case), align="right")
        for method, color, shape, shift in (("agent", TEAL, "o", -.21), ("exp6", ORANGE, "D", 0),
                                             ("dp", PURPLE, "s", .21)):
            row = absolute.loc[case, method]
            marker(left, row, "completion_pct", y+shift, color, shape, 5.2 if shift < 0 else 4)
        row = contrasts.loc[case, "dp"]
        marker(right, row, "completion_pct", y, TEAL)
        label(right, 1.28, y, f"{row.completion_pct:+.2f}", TEAL, True, "right")
    return fig


def comparison(table):
    fig = page("Two Y placements on the same sheet",
               "Experiment 7    /    Unchanged sensitive sites and budgets    /    4,000 paired scenarios per placement",
               "Bars show 95% bootstrap intervals. Dashed lines mark the goals. Exposure includes failures on valid trials. "
               "Each placement has its own reset distribution.", 8.3)
    cases = (("original", ORANGE, "D", -.15), ("centered", TEAL, "o", .15))
    legend(fig, [(LABELS[k], col, m) for k, col, m, _ in cases], .839)
    fields = zip(METRICS, ("Exact builds ≥ 85%", "Damage < 10%", "Mean exposure ≤ 10"),
                 (85, 10, 10), (100, 100, 32), strict=True)
    for i, (metric, title, goal, limit) in enumerate(fields):
        high = table.loc[["original", "centered"]]["high_" + metric].max()
        top = min(limit, max(high * 1.08, goal * 1.2))
        ax = fig.add_axes([.18 + .278*i, .125, .184, .622])
        horizontal(ax, title, len(METHODS), (-.02*top, 1.02*top), goal, i < 2)
        for y, (method, name) in enumerate(METHODS.items()):
            if not i:
                label(ax, -.77, y, name, TEAL if not y else INK, y == 0)
            if y in (1, 4):
                ax.axhline(y-.5, color=RULE)
            for case, col, shape, offset in cases:
                row = table.loc[case, method]
                marker(ax, row, metric, y+offset, col, shape, size=4.5)
                value = f"{row[metric]:.1f}%" if i < 2 else f"{row[metric]:.2f}"
                label(ax, 1.27, y+offset, value, col, align="right")
    return fig


def learning(data):
    fig = page("Learning to complete the target",
               "Experiment 7    /    Fixed hybrid probes    /    Mean and range across five training seeds",
               "Panels show exact builds. Training probes revisit known scenarios. Validation probes use separate targets. "
               "Shading shows the range across fits.", 8.)
    fields = (("train_complete_pct", "Training", PURPLE, "D"),
              ("validation_complete_pct", "Validation", TEAL, "o"))
    legend(fig, [(name, color, symbol) for _, name, color, symbol in fields], .837)
    for i, (method, title) in enumerate(VARIANT.items()):
        group = data.loc[data.method == method].sort_values("updates")
        ax = fig.add_axes([.084 + .316*(i % 3), .495 - .343*(i // 3), .253, .224])
        clean(ax)
        ax.set_title(title, loc="left", color=INK, fontsize=11, weight="bold", pad=8)
        ax.set_ylim(-2, 102)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", color=RULE, lw=.8)
        x = group.updates
        ax.set_xticks(np.linspace(0, x.max(), 5, dtype=int))
        if i >= 3:
            ax.set_xlabel("Gradient updates", color=MUTED, size=10, labelpad=5)
        for key, _, color, shape in fields:
            ax.fill_between(x, group[key+"_min"], group[key+"_max"], color=color, alpha=.10, lw=0)
            ax.plot(x, group[key+"_mean"], color=color, marker=shape, lw=1.8, ms=4)
    return fig


def ablations(data):
    contrasts = data[data.method.eq("combined") & data.reference.notna()].set_index("reference")
    fig = page("Reward and goal ablations on validation targets",
               "Combined reward minus each alternative    /    Five paired fits    /    Four equally weighted targets with 100 scenarios each",
               "Bars show 95% bootstrap intervals. Positive completion and negative damage or exposure favor the combined agent. "
               "The blind control keeps the reward.", 5.6)
    for i, (key, title) in enumerate(zip(METRICS, ("Exact builds (pp)", "Damage (pp)", "Exposure (units)"))):
        ax = fig.add_axes([.197 + .271*i, .18, .18, .526])
        horizontal(ax, title, len(contrasts))
        ax.margins(x=.10)
        for j, (method, row) in enumerate(contrasts.iterrows()):
            if not i:
                label(ax, -.89, j, VARIANT[method], INK, True)
            if method == "blind":
                ax.axhline(j-.5, color=RULE)
            color = PURPLE if method == "blind" else TEAL
            marker(ax, row, key, j, color)
            label(ax, 1.29, j, f"{row[key]:+.2f}", color, True, "right")
    return fig


def geometry(data):
    fig = page("Target geometry and initial occupancy",
               "Experiment 7    /    Periodic 3 × 2 sheet    /    Site IDs mark the required silicon atoms",
               "Short edges continue across opposite boundaries. Initial occupancy is the mean fraction of target sites filled at reset. "
               "Exact builds average five fits.", 8.2)
    lattice = Lattice(3, 2)
    # Translate the plotting window once for every target. All target bonds,
    # including the ring across the periodic seam, then fit in a single tile.
    box = lattice.box[:2]
    xy = (lattice.positions[:, :2] + box / [6, 4]) % box
    legend(fig, [("Target", TEAL, "o"), ("Sensitive target", ORANGE, "o"),
                 ("Sensitive carbon", ORANGE, "D"), ("Protected", MUTED, "x")], .842)
    names = ("New starts", "New placements", "New shapes", "Y placement", "Size transfer")
    for i, (case, target) in enumerate(TARGETS.items()):
        x, y = .126 + (i // 2)*.187, .557 - (i % 2)*.34
        if i % 2 == 0:
            fig.text(x, .77, names[i//2], ha="center", color=INK, size=11.2, weight="bold")
        fig.text(x, y+.16, LABELS.get(case, case), color=MUTED, size=10, ha="center", weight="bold")
        ax = fig.add_axes([x-.085, y-.087, .17, .228])
        ax.set(aspect="equal", xlim=(0, box[0]), ylim=(0, box[1]))
        ax.axis("off")
        for a, b in lattice.edges:
            selected = a in target and b in target
            for s, t in ((a, b), (b, a)):
                mid = xy[s] + lattice.delta(lattice.positions[t] - lattice.positions[s])[:2]/2
                ax.plot(*np.stack([xy[s], mid]).T, color=TEAL if selected else RULE,
                        solid_capstyle="round", lw=2.3 if selected else 1.2)
        ax.scatter(*xy.T, s=22, color=RULE)
        ax.scatter(*xy[6], s=56, marker="x", lw=2, c=MUTED, zorder=3)
        for s in (4, 11):
            ax.scatter(*xy[s], s=43, marker="D", color=ORANGE, zorder=3)
        for s in target:
            ax.scatter(*xy[s], s=134, c=ORANGE if s in (4, 11) else TEAL,
                       zorder=4, clip_on=False, lw=0)
            ax.text(*xy[s], str(s), color="white", ha="center", va="center", zorder=5, size=6.7, weight="bold")
        row = data.loc[case]
        fig.text(x, y-.118, f"Initial occupancy {row.initial_accuracy_pct:.1f}%", ha="center", color=MUTED, size=9.6)
        fig.text(x, y-.149, f"Exact builds {row.completion_pct:.1f}%", ha="center", color=TEAL, size=10, weight="bold")
    return fig


def validation(out):
    learning(pd.read_csv(out / "learning.csv")).savefig(out / "learning.png", dpi=150)
    ablations(pd.read_csv(out / "validation_levels.csv")).savefig(out / "ablation.png", dpi=150)


def test(out):
    data = pd.read_csv(out / "summary.csv").set_index(["case", "method"])
    contrasts = pd.read_csv(out / "contrasts.csv").set_index(["case", "reference"])
    starts = pd.read_csv(out / "geometry.csv").set_index("case")
    starts["completion_pct"] = data.xs("agent", level="method").completion_pct
    geometry(starts).savefig(out / "geometry.png", dpi=150)
    generalization(data, contrasts).savefig(out / "generalization.png", dpi=150)
    comparison(data).savefig(out / "comparison.png", dpi=150)
