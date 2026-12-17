"""Plot measured paired effects and tradeoffs for the sensitive Y challenge."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
import pandas as pd


def paired_figure(results, stage="final"):
    data = pd.read_csv(results / f"{stage}_summary.csv")
    scores = data[data.target == "y-risk"].set_index("method")
    contrasts = pd.read_csv(results / f"{stage}_contrasts.csv")
    diffs = contrasts[contrasts.target == "y-risk"].set_index(["method", "reference"])
    order = ["router", "features", "filter", "both", "planner_two"]
    names = ["Original router", "Learned flags", "Filter alone", "Flags + filter", "Planner at dose 2"]
    effects = [(0., 0., 0.)]
    for name in order[1:]:
        if name == "planner_two":
            row = diffs.loc[("router", name)]
            effects.append((-row.delta_pp, -row.high_pp, -row.low_pp))
        else:
            row = diffs.loc[(name, "router")]
            effects.append((row.delta_pp, row.low_pp, row.high_pp))

    ink, gray = "#122e42", "#4d6672"
    colors = [gray, "#754687", "#076c75", "#076c75", "#8a5520"]
    fig = plt.figure(figsize=(12, 4.65), facecolor="white")
    fig.text(.035, .90, "Keeping silicon on a sensitive target", fontsize=21, weight="bold", color=ink)
    n = int(scores.loc["router"].scenarios)
    fig.text(.036, .827, f"Y-risk    /    {n} matched scenarios per fit    /    3 training seeds"
             "    /    Hybrid simulation", fontsize=11, color=gray)
    ax = fig.add_axes([.327, .22, .30, .49])
    ax.set_ylim(-.5, 4.5)
    low, high = min(d[1] for d in effects), max(d[2] for d in effects)
    ax.set_xlim(min(-1, low) - .6, max(1, high) + .6)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(2 if high - low <= 12 else 4))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.0f}" if x else "0"))
    ax.tick_params(length=0, colors=gray, labelsize=10)
    ax.grid(axis="x", lw=.65, color="#dce6e9")
    ax.axvline(0, color=gray, lw=1.2)
    for x, name in zip([.035, .282, .478, .722, .831, .949],
                       ["Policy", "Exact", "Δ exact vs. original (pp)", "Damage", "Actions", "Exposure"]):
        fig.text(x, .745, name, weight="bold", fontsize=10.4, color=ink,
                 ha="left" if x < .1 else "center")
    for i, method in enumerate(order):
        ypos = 4 - i
        y = .22 + (ypos + .5) * .49 / 5
        row = scores.loc[method]
        delta, lo, hi = effects[i]
        if i:
            ax.plot([lo, hi], [ypos, ypos], lw=2.7, color=colors[i], solid_capstyle="round")
            ax.scatter(delta, ypos, s=90, c=colors[i], edgecolors="white", zorder=3)
        else:
            ax.scatter(0, ypos, marker="D", s=58, c=gray, edgecolors="white", zorder=3)
        fig.text(.035, y, names[i], fontsize=11.2, color=colors[i], weight="bold", va="center")
        for x, value in zip([.282, .722, .831, .949],
                            [f"{row.completion_pct:.1f}%", f"{row.damage_pct:.1f}%",
                             f"{row.actions:.2f}", f"{row.exposure:.2f}"]):
            fig.text(x, y, value, fontsize=11.2, va="center", ha="center", color=ink)
    fig.text(.035, .085, "Bars show paired 95% bootstrap intervals in percentage points. "
             "All costs include failures. Exposure is synthetic.", fontsize=10.5, color=gray)
    fig.text(.035, .035, "The learned flags alone are the primary comparison. "
             "The filter changes a decision only when the other proposal preserves the site.",
             fontsize=10, color=gray)
    return fig


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[3] / "results/experiment2"
    paired_figure(results).savefig(results / "paired.png", dpi=180)
