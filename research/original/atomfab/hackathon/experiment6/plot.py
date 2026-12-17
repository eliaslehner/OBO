"""Place the two target diagrams alongside the measured rates and uncertainty."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .run import CASES, LABELS, N, OUTPUT, declaration, environment
from atomfab_gym.visualization.report_html import lattice_projection

INK, MUTED, TEAL, ORANGE = "#143449", "#496576", "#006b65", "#b04714"
RULE, TINT = "#cddce3", "#e7f5ef"


def target(ax, case):
    with environment(declaration(case)) as env:
        xy, edges = lattice_projection(env.lattice)
        sites = env.design.target
    ax.set(aspect="equal", xlim=(1.34, 6.25), ylim=(2., 6.78))
    ax.axis("off")
    for a, b in edges:
        active = a in sites and b in sites
        ax.plot(*xy[[a, b]].T, color=TEAL if active else RULE, lw=4 if active else 1.6)
    ax.scatter(*xy.T, s=48, color=RULE, zorder=3)
    ax.scatter(*xy[11], marker="D", s=830, color="white", ec=ORANGE, lw=2, zorder=4)
    for site in sites:
        ax.scatter(*xy[site], s=560, c=ORANGE if site == 11 else TEAL, zorder=5)
        ax.text(*xy[site], str(site), color="white", fontsize=10, ha="center",
                va="center", weight="bold", zorder=6)


def figure(root):
    with (root / "summary.csv").open(newline="") as file:
        rows = {(r["case"], r["method"]): r for r in csv.DictReader(file)}
    fig = plt.figure(figsize=(12.7, 6.4))
    fig.text(.035, .91, "Moving the Y by one bond", fontsize=21, color=INK, weight="bold")
    fig.text(.036, .85, f"Experiment 6    /    AtomFab hybrid simulation    /    {N:,} paired trials per placement",
             fontsize=11, color=MUTED)
    fig.add_artist(plt.Line2D([.034, .971], [.459, .459], transform=fig.transFigure,
                              lw=1.1, color=RULE, zorder=0))
    for i, case in enumerate(CASES):
        y = .62 - i * .32
        title = ("Original Y", "Shifted Y")[i]
        fig.text(.036, y+.024, title, fontsize=12, weight="bold", color=INK)
        fig.text(.036, y-.018, ("11 on arm", "11 at center")[i], fontsize=10, color=ORANGE)
        target(fig.add_axes([.117, y-.135, .133, .27]), case)
        for j, name in enumerate(("Damage penalty", "Completion only", "Planner at dose 2")):
            fig.text(.268, y + (1-j)*.08, name, fontsize=10.6, va="center",
                     weight="bold" if not j else "normal", color=TEAL if not j else MUTED)
    for left, field, title, lo, hi, threshold, ticks in (
            (.423, "completion_pct", "Exact builds ≥ 85%", 65, 95, 85, [65, 75, 85, 95]),
            (.726, "damage_pct", "Damage < 10%", 5, 35, 10, [5, 10, 20, 30])):
        ax = fig.add_axes([left, .14, .185, .64])
        ax.set(xlim=(lo, hi), ylim=(-1, 7), yticks=[], xticks=ticks)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=10)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_title(title, fontsize=12, weight="bold", color=INK, loc="left", pad=6)
        ax.axvspan(*((threshold, hi) if field == "completion_pct" else (lo, threshold)), color=TINT)
        ax.grid(axis="x", color=RULE, lw=.8)
        ax.axvline(threshold, lw=1.2, color=TEAL, ls="--")
        ax.axhline(3., lw=1.1, color=RULE)
        for i, case in enumerate(CASES):
            for j, method in enumerate(LABELS):
                row = rows[case, method]
                mid, low, high = (float(row[prefix + field]) for prefix in ("", "low_", "high_"))
                y = 6 - 4*i - j
                color = TEAL if not j else MUTED
                ax.plot([low, high], [y, y], color=color, lw=2.2, solid_capstyle="round")
                ax.scatter(mid, y, color=color, s=65 if not j else 40, zorder=3)
                label = Decimal(row[field]).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
                ax.text(1.05, y, f"{label}%", transform=ax.get_yaxis_transform(), va="center",
                        color=color, fontsize=10.7, weight="bold" if not j else "normal")
    fig.text(.036, .035, "Lines show 95% Wilson intervals. Green shading marks each goal. "
             "The diagrams show the local targets around sensitive site 11.", color=MUTED, fontsize=10)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    root = parser.parse_args().root
    figure(root).savefig(root / "comparison.png", dpi=150)
