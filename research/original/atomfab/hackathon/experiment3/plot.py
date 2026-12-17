"""Plot measured paired effects separately from the exploratory model calculation."""
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
import pandas as pd

from .design import OUTPUT

NAVY, TEAL, ORANGE, GRAY = "#122e42", "#036d72", "#924806", "#506678"


def comparison(results=OUTPUT, stage="final"):
    data = pd.read_csv(results / f"{stage}_summary.csv")
    data = data[data.target == "y-risk"].set_index("method")
    contrasts = pd.read_csv(results / f"{stage}_contrasts.csv")
    effects = contrasts[(contrasts.target == "y-risk") &
                        (contrasts.reference == "planner_two")].set_index("method")
    labels = [("reach", "Learned transitions", TEAL), ("economy", "With resource costs", TEAL),
              ("public", "Public rates only", NAVY), ("public_two", "Public rates at dose 2", NAVY),
              ("rescue", "Memory handoff", ORANGE), ("previous", "Previous agent", ORANGE),
              ("planner", "Stock planner", GRAY), ("planner_two", "Planner at dose 2", GRAY)]
    fig = plt.figure(figsize=(12.7, 6), facecolor="white")
    fig.text(.028, .925, "Building the Y with a sensitive target", fontsize=21, weight="bold", color=NAVY)
    n = data.loc["reach", "episodes"]
    fig.text(.029, .863, f"Hybrid simulation    /    {n} matched scenarios    /    "
             "Costs include successful and failed builds", color=GRAY, fontsize=11.5)
    ax = fig.add_axes([.337, .193, .29, .57])
    ax.set_ylim(-.5, len(labels)-.5)
    low = min(0, effects.low_pp.min()) - 1
    high = max(0, effects.high_pp.max()) + 1
    ax.set_xlim(low, high)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(5 if high - low <= 35 else 10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    ax.tick_params(length=0, colors=GRAY, labelsize=10)
    ax.grid(axis="x", lw=.65, color="#dce6e9")
    ax.axvline(0, color=GRAY, lw=1.1)
    for x, name in zip([.03, .268, .482, .708, .825, .94],
                       ["Policy", "Exact", "Δ vs. planner at dose 2 (pp)", "Damage", "Actions", "Exposure"]):
        fig.text(x, .798, name, weight="bold", fontsize=10.4, color=NAVY,
                 ha="left" if x < .1 else "center")
    for i, (name, label, color) in enumerate(labels):
        pos = len(labels) - 1 - i
        y = .193 + (pos + .5) * .57 / len(labels)
        row = data.loc[name]
        if name != "planner_two":
            delta = effects.loc[name]
            ax.plot([delta.low_pp, delta.high_pp], [pos, pos], lw=2.7,
                    color=color, solid_capstyle="round")
            ax.scatter(delta.delta_pp, pos, s=90, c=color, edgecolors="white", zorder=3)
        else:
            ax.scatter(0, pos, marker="D", s=58, c=color, edgecolors="white", zorder=3)
        fig.text(.03, y, label, fontsize=11.2, color=color, weight="bold", va="center")
        for x, value in zip([.268, .708, .825, .94],
                            [f"{row.completion_pct:.2f}%", f"{row.damage_pct:.2f}%",
                             f"{row.actions:.2f}", f"{row.exposure:.2f}"]):
            fig.text(x, y, value, fontsize=11.2, va="center", ha="center", color=NAVY)
    fig.text(.029, .082, "Bars show paired 95% bootstrap intervals in percentage points. "
             "Each draw keeps all fitted models together.", fontsize=10.7, color=GRAY)
    fig.text(.029, .039, "Learned transitions and the cost variant average five fits. "
             "The previous agent and the memory intervention average three.", fontsize=10.4, color=GRAY)
    return fig


def sensitivity(results=OUTPUT):
    data = pd.read_csv(results / "sensitivity.csv")
    learned = data[data.agent.str.startswith("reach-")].groupby("slip_factor").model_completion_pct
    ref = data[data.agent == "planner_two"]
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    fig.subplots_adjust(left=.115, right=.935, top=.74, bottom=.24)
    fig.text(.045, .891, "What if unintended moves were less frequent?",
             color=NAVY, fontsize=17, weight="bold")
    fig.text(.046, .816, "Model predictions on development starts only    /    Frozen decisions",
             color=GRAY, fontsize=10.5)
    ax.fill_between(learned.mean().index, learned.min(), learned.max(), alpha=.13, color=TEAL)
    for ys, label, color in [(learned.mean().values, "Learned transitions", TEAL),
                              (ref.model_completion_pct.values, "Planner at dose 2", ORANGE)]:
        ax.plot([0, .5, 1], ys, "-o", lw=2.4, ms=7, color=color, label=label)
    ax.set_xticks([0., .5, 1.], ["None", "Half", "Published rate"])
    ax.set_ylabel("Expected completion (%)", color=NAVY)
    ax.tick_params(colors=GRAY, length=0, pad=6)
    ax.grid(axis="y", color="#dce6e9")
    ax.spines[:].set_visible(False)
    ax.legend(loc="best", frameon=False, labelcolor="linecolor")
    fig.text(.045, .07, "The band spans five fits. Removed probability goes to a miss. "
             "No physical beam rates were measured.", color=GRAY, fontsize=10.2)
    return fig


if __name__ == "__main__":
    comparison().savefig(OUTPUT / "comparison.png", dpi=155)
    sensitivity().savefig(OUTPUT / "sensitivity.png", dpi=155)
