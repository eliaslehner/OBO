"""Model-based upper limits beside the separately measured paired effects."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .design import FACTORS, OUTPUT

INK, GRAY, TEAL, ORANGE, GRID = "#173646", "#425f70", "#006866", "#a34613", "#dbe6eb"


def figure(root):
    with (root / "bounds.csv").open(newline="") as file:
        bound = [row for row in csv.DictReader(file) if float(row["factor"]) == 1.]
    with (root / "contrasts.csv").open(newline="") as file:
        effects = {row["factor"]: row for row in csv.DictReader(file) if row["reference"] == "exp4"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 5.85))
    fig.subplots_adjust(left=.077, bottom=.242, top=.724, right=.921, wspace=.37)
    fig.text(.028, .91, "How far can 10 exposure units take us?", color=INK, fontsize=21, weight="bold")
    fig.text(.03, .845, "Experiment 5    /    Y-risk    /    800 paired scenarios    /    5 calibrations per setting",
             fontsize=11.7, color=GRAY)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=GRAY, labelsize=10.4)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.9)
    a.set_title("Published rate · Model upper bound", loc="left", color=INK, fontsize=13, weight="bold", pad=15)
    x = np.linspace(7.5, 15, 501)
    y = 100 * np.min([float(r["score"]) + float(r["price"])*x for r in bound], axis=0)
    cap = min(float(r["upper_10_pct"]) for r in bound)
    need = max(float(r["min_build_for_80"] or "-inf") for r in bound)
    a.set(xlim=(7.5, 15), ylim=(69, 84), yticks=[70, 75, 80], xticks=[8, 10, 12, 14])
    a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    a.grid(axis="y", color=GRID, lw=.9)
    a.fill_between(x, 68, y, color="#e2f1f0")
    a.plot(x, y, color=TEAL, lw=2.6)
    a.plot([10, 10, need], [cap, 80, 80], color=ORANGE, lw=1.4, ls="--")
    a.scatter([10, need], [cap, 80], s=56, c=TEAL, zorder=3)
    a.scatter(10, 80, s=58, marker="D", c=ORANGE, zorder=3)
    a.annotate("Goal", (10, 80), xytext=(0, 10), textcoords="offset points", ha="center",
               color=ORANGE, fontsize=10.4, weight="bold")
    a.annotate(f"At most {cap:.2f}%", (10, cap), xytext=(1, -22), textcoords="offset points",
               color=TEAL, fontsize=10.5, weight="bold")
    a.annotate(f"At least {need:.2f} units", (need, 80), xytext=(9, -38), textcoords="offset points",
               ha="center", color=TEAL, fontsize=10.5, weight="bold")
    a.set_xlabel("Mean build exposure", color=GRAY, labelpad=10)
    a.set_ylabel("Expected completion", color=GRAY, labelpad=9)

    b.set_title("Completion gain over experiment 4", loc="left", color=INK, fontsize=13, weight="bold", pad=15)
    b.axhspan(-.5, .5, color="#e2f1f0", zorder=0)
    b.axvline(0, color=INK, ls="--", lw=1.1)
    b.set_ylim(-.5, 5.5)
    b.set_yticks(range(6), ["Pooled", "0%", "25%", "50%", "75%", "100%"])
    b.set_xlabel("Paired difference in percentage points", color=GRAY, labelpad=10)
    b.set_ylabel("Share of published motion rate", color=GRAY, labelpad=9)
    for i, f in enumerate(("all", *map(str, FACTORS))):
        row = effects[f]
        mid, lo, hi = [float(row[k + "_completion_pct"]) for k in ("delta", "low", "high")]
        b.plot([lo, hi], [i, i], lw=2.3, color=TEAL, solid_capstyle="round")
        b.scatter(mid, i, s=63, color=TEAL, edgecolors="white", zorder=3)
        label = Decimal(row["delta_completion_pct"]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        b.text(1.025, i, f"{label:+.2f}", va="center", fontsize=10.5, color=INK,
               transform=b.get_yaxis_transform(), weight="bold" if i in (0, 5) else "normal")
    fig.text(.03, .076, "Left   /   The discrete model assumes known rates, free calibration and successful validation of each legal swap.",
             color=GRAY, fontsize=10.35)
    fig.text(.03, .032, "Right   /   Hybrid simulations. Lines show paired 95% bootstrap intervals. The pooled result weights the five rates equally.",
             color=GRAY, fontsize=10.35)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    root = parser.parse_args().root
    figure(root).savefig(root / "comparison.png", dpi=165)
