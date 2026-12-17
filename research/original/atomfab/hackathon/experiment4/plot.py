"""Publish paired effects and a separate model-only development curve."""
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .design import FACTORS, N, OUTPUT, read

INK, GRAY, TEAL, ORANGE, BLUE = "#173646", "#425f70", "#006866", "#a34613", "#185e9a"
GRID = "#dbe6eb"


def effects(root):
    data = pd.read_csv(root / "contrasts.csv", dtype={"factor": str})
    data = data[data.method == "learned"].set_index(["factor", "reference"])
    rows = pd.read_csv(root / "summary.csv", dtype={"factor": str})
    ours = rows[rows.method == "learned"].set_index("factor")
    factors = [*(str(f) for f in FACTORS), "all"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.85), sharey=True,
                             gridspec_kw={"width_ratios": [1., 1., .86]})
    fig.subplots_adjust(left=.095, bottom=.225, top=.717, right=.97, wspace=.16)
    fig.text(.028, .91, "Calibrating a planner when unintended moves become rarer",
             fontsize=20, weight="bold", color=INK)
    fig.text(.03, .848, f"Y-risk    /    {N} paired scenarios    /    5 calibrations per setting    /    "
             "All attempts, including failures", color=GRAY, fontsize=11.4)
    for i, ax in enumerate(axes):
        ax.set_ylim(-.5, 5.5)
        ax.axhspan(-.5, .5, facecolor="#e8f4f4", zorder=0)
        ax.tick_params(length=0, pad=7, colors=GRAY, labelsize=10.4)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.axvline(10 if i == 2 else 0, color=INK, lw=1.2, ls="--", zorder=1)
    axes[0].set_yticks(range(6), ["Pooled", "100%", "75%", "50%", "25%", "0%"])
    axes[0].set_ylabel("Share of published unintended rate", color=INK, fontsize=10.3, labelpad=12)
    settings = [("Against classical planners", ("planner_two", "planner"), ("Dose 2", "Stock")),
                ("Against fixed rates", ("nominal", "midpoint"), ("Published", "Half")),
                ("Exposure per attempt", ("exposure", "amortized_exposure"), ("Build", "With probes"))]
    for i, (ax, (title, methods, legend)) in enumerate(zip(axes, settings, strict=True)):
        ax.set_title(title, fontsize=12.4, weight="bold", color=INK, pad=24)
        ax.set_xlabel("Synthetic units" if i == 2 else "Completion difference (pp)",
                      color=INK, labelpad=8, fontsize=10.4)
        for group, (method, desc) in enumerate(zip(methods, legend, strict=True)):
            hue, mark = [(TEAL, "o"), (ORANGE, "s")][group]
            for j, factor in enumerate(factors):
                if i < 2:
                    v, lo, hi = data.loc[(factor, method), ["delta_pp", "low_pp", "high_pp"]]
                else:
                    v, lo, hi = (ours.loc[factor, k + method] for k in ("", "low_", "high_"))
                y = 5 - j + (.14 if not group else -.14)
                ax.plot([lo, hi], [y, y], color=hue, lw=2, solid_capstyle="round")
                ax.plot(v, y, marker=mark, ms=7.6, mec="white", mew=.9, color=hue,
                        label=desc if j == 0 else None, ls="none")
        ax.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .99),
                  fontsize=10, handletextpad=.1, borderaxespad=0, labelcolor="linecolor")
    # Keep both completion panels on the same numeric scale.
    bounds = np.array([a.get_xlim() for a in axes[:2]])
    for a in axes[:2]:
        a.set_xlim(bounds[:, 0].min(), bounds[:, 1].max())
    fig.text(.03, .065, "Positive differences favor the calibrated planner. Lines show 95% bootstrap intervals "
             "from 10,000 resamples of whole scenarios.", color=GRAY, fontsize=10.25)
    fig.text(.03, .026, "The pooled row weights all five settings equally. The right panel includes the 10-unit "
             "target and the cost of 256 probes spread across 800 attempts.", color=GRAY, fontsize=10.25)
    return fig


def tradeoff(root):
    dev = pd.read_csv(root / "development.csv")
    price = read(root / "freeze.json")["price"]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.7))
    fig.subplots_adjust(left=.065, bottom=.247, top=.698, right=.97, wspace=.24)
    fig.text(.028, .89, "What the exposure price changes", fontsize=19, weight="bold", color=INK)
    fig.text(.03, .809, "Development model    /    384 sampled starts    /    True rates supplied to the solver",
             color=GRAY, fontsize=11.4)
    for ax, metric, title in zip(axes, ["completion_pct", "damage_pct", "exposure"],
                                ["Exact builds (%)", "Damage (%)", "Synthetic exposure"], strict=True):
        ax.set_title(title, fontsize=12, weight="bold", color=INK, loc="left")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.tick_params(length=0, colors=GRAY, labelsize=10, pad=5)
        ax.axvline(price, ls="--", color=GRAY, lw=1.15)
        if metric == "exposure":
            ax.axhline(10, ls=":", color=INK, lw=1.4)
        for f, color, marker, name in [(0., INK, "s", "None"), (.5, ORANGE, "^", "Half"),
                                       (1., TEAL, "o", "Published")]:
            rows = dev[dev.factor == f].sort_values("price")
            ax.plot(rows.price, rows[metric], color=color, marker=marker, markersize=4.8,
                    markeredgewidth=.5, markeredgecolor="white", lw=1.45, label=name)
        ax.set_xlabel("Price per exposure unit", color=INK, labelpad=6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.018, .02),
               frameon=False, ncol=3, labelcolor="linecolor", fontsize=10)
    fig.text(.36, .061, f"Points show model expectations at tested prices. The dashed line marks the frozen price of {price:g}.",
             color=GRAY, fontsize=10.1)
    return fig


def publish(root=OUTPUT):
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "axes.unicode_minus": True}):
        for plot in (effects, tradeoff):
            fig = plot(root)
            fig.savefig(root / f"{plot.__name__}.png", dpi=170, facecolor="white",
                        metadata={"Title": fig.texts[0].get_text(), "Source": "AtomFab experiment 4"})
            plt.close(fig)


if __name__ == "__main__":
    publish()
