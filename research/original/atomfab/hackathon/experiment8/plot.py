"""Render the four Experiment 8 figures from archived tables alone."""
import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, ScalarFormatter

from . import OUT
from .analysis import METHODS, SCENARIOS


INK, MUTED, RULE = "#143449", "#496576", "#d9e3e7"
TEAL, ORANGE, PURPLE, BLUE = "#006b65", "#b04714", "#605391", "#235a90"
LABELS = ["CTMC planner", "Physical RL", "Dose-aware", "Greedy 1 s", "Greedy 5 s",
          "Greedy 10 s", "Random", "Oracle CTMC"]


def page(title, subtitle, note, height=5.8):
    fig = Figure(figsize=(13.2, height), facecolor="white")
    fig.text(.04, 1-.52/height, title, size=20, weight="bold", color=INK)
    fig.text(.041, 1-.87/height, subtitle, size=11, color=MUTED)
    fig.text(.041, .2/height, note, size=10, color=MUTED)
    return fig


def axes(fig, rect, title, xlabel, grid="y"):
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
    ax.set_title(title, fontsize=11, weight="bold", color=INK, loc="left", pad=13)
    ax.set_xlabel(xlabel, fontsize=10, color=MUTED, labelpad=8)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=RULE, lw=.9)
    return ax


def key(ax):
    ax.legend(loc="upper left", fontsize=9.5, labelcolor=INK, frameon=False, borderpad=.1)


def mechanism(folder):
    cross = pd.read_csv(folder / "cross_sections.csv")
    spill = pd.read_csv(folder / "spillover.csv").query("dx_A == 0").set_index("keV")
    dwell = pd.read_csv(folder / "dwell_ctmc.csv").query("keV == 60")
    fig = page("Where does the silicon land before the beam switches off?",
               "One Si atom   /   35 pA   /   Centered 2.98 Å Gaussian probe   /   Fixed local geometry",
               "Indirect combines the two other neighbors. Synthetic values use a sensitive direct aim at dose 2 and an ordinary indirect aim at dose 1.")
    a = axes(fig, [.075, .205, .23, .53], "Exchanges per damage event", "First event · log scale")
    direct = [spill.synth_sensitive.iloc[0], spill.at[55, "direct_selectivity"], spill.at[60, "direct_selectivity"]]
    other = [spill.synth_both.iloc[0], spill.at[55, "indirect_selectivity"], spill.at[60, "indirect_selectivity"]]
    for data, name, shift, color in [(direct, "Direct", -.18, TEAL), (other, "Indirect", .18, ORANGE)]:
        bars = a.bar(np.arange(3)+shift, data, .34, label=name, color=color)
        a.bar_label(bars, fmt="%.2f", fontsize=8.5, padding=4, color=color)
    a.set_xticks(range(3), ["Synthetic", "55 keV", "60 keV"])
    a.set_yscale("log")
    a.set_ylim(1, 500)
    a.set_yticks([1, 5, 10, 50, 100, 500])
    a.yaxis.set_major_formatter(ScalarFormatter())
    key(a)

    b = axes(fig, [.383, .205, .23, .53], "Cost of a lower beam energy", "Beam energy (keV)")
    for metric, color, label in [("relative_time", PURPLE, "Exchange time"),
                                  ("selectivity", TEAL, "Exchange / knock-on")]:
        ys = cross[metric] / cross[metric].iloc[-1]
        b.plot(cross.keV, ys, color=color, marker="o", lw=2, label=label)
        b.annotate(f"{ys.iloc[0]:.2f}×", (55, ys.iloc[0]), xytext=(8, 3), weight="bold",
                   textcoords="offset points", color=color, fontsize=10)
    b.set_xticks(cross.keV)
    b.set_yticks([1, 4, 8, 12, 16], ["1×", "4×", "8×", "12×", "16×"])
    b.set_ylim(.5, 16)
    b.legend(loc="upper right", fontsize=9.5, labelcolor=INK, frameon=False, borderpad=.1)

    c = axes(fig, [.695, .205, .265, .53], "Events within one dwell at 60 keV", "Dwell (seconds)")
    for field, color, label in [("p_multiple", BLUE, "Two or more events"),
                                 ("p_back_jump", ORANGE, "Aimed hop then reversal"),
                                 ("p_post_knock_on", PURPLE, "Knock-on after exchange")]:
        line = c.plot(dwell.dwell_s, dwell[field], color=color, label=label, lw=2.3)[0]
        line.set_marker("o")
        line.set_markevery(np.flatnonzero(dwell.dwell_s.isin([1, 5, 10])).tolist())
    c.set_xticks([1, 5, 10, 15])
    c.set_ylim(0, .47)
    c.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    key(c)
    return fig


def benchmark(folder):
    data = pd.read_csv(folder / "summary.csv").query("task == 'all' and fit <= 0")
    fig = page("How often do the controllers finish the structure?",
               "60 keV   /   Dimer, trimer and chevron   /   Two layouts each   /   600 paired scenarios per interaction setting",
               "All attempts count. Physical RL averages five fits on shared seeds. Dose-aware and Oracle CTMC can use the true interaction rates.", 7)
    colors, symbols = (TEAL, BLUE, ORANGE), ("o", "s", "^")
    keys = [Line2D([], [], color=c, marker=m, ms=7, lw=0, label=s.title())
            for c, m, s in zip(colors, symbols, SCENARIOS, strict=True)]
    fig.legend(handles=keys, frameon=False, loc="center left", labelcolor=INK, fontsize=11,
               bbox_to_anchor=(.034, .802), ncols=3, handletextpad=.1)
    for i, (metric, title) in enumerate([("completion_pct", "Exact completion"),
                                        ("damage_pct", "Modeled knock-on"),
                                        ("dwell_s", "Mean delivered seconds")]):
        ax = axes(fig, [.17 + i*.27, .117, .235, .57], title, "", "x")
        y = np.arange(len(METHODS))
        ax.set_ylim(len(y)-.45, -.55)
        ax.set_yticks(y, LABELS if not i else [""]*len(y), color=INK, fontsize=11)
        if not i:
            for label in ax.get_yticklabels()[:2]:
                label.set_weight("bold")
        ax.axhline(1.5, color=RULE)
        ax.axhline(6.5, color=RULE)
        values = data[data.scenario != "all"].pivot(index="method", columns="scenario",
                                                    values=metric).loc[list(METHODS)]
        for scenario, marker, color, delta in zip(SCENARIOS, symbols, colors, [-.185, 0, .185], strict=True):
            ax.scatter(values[scenario], y+delta, marker=marker, color=color, s=35, zorder=3)
        if i < 2:
            limit = 100 if not i else np.ceil(values.max().max()/10)*10 + 5
            ax.set_xlim(-2, limit+2)
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        else:
            ax.set_xlim(0, values.max().max()*1.08)
    return fig


def voltage(folder):
    data = pd.read_csv(folder / "voltage.csv").query("task == 'all'")
    fig = page("Does a lower knock-on rate buy more finished structures?",
               "CTMC planner   /   Conservative trimer and chevron   /   400 paired scenarios per energy and budget",
               "Survival means no modeled knock-on. A short or undamaged trial can still end without reaching the target. Dwell includes failures.", 6.2)
    colors = {55: TEAL, 57: "#2483a7", 58: PURPLE, 59: "#bf5a83", 60: ORANGE}
    keys = [Line2D([], [], color=c, marker="o", ms=7, lw=0, label=f"{k} keV") for k, c in colors.items()]
    keys.extend(Line2D([], [], color=INK, marker=m, ms=6, ls=ls, label=name)
                for m, ls, name in [("o", "-", "Fixed budget"), ("s", "--", "Rate-scaled budget")])
    fig.legend(handles=keys, frameon=False, loc="center left", labelcolor=INK, fontsize=10,
               bbox_to_anchor=(.033, .79), ncols=7, handletextpad=.35, columnspacing=1.5)
    for i, title in enumerate(("Exact completion", "Survival")):
        ax = axes(fig, [.087 + .47*i, .19, .383, .47], title, "Mean delivered seconds · log scale")
        for budget, marker, style, size in [("scaled", "s", "--", 115), ("fixed", "o", "-", 60)]:
            rows = data[data.budget == budget].sort_values("kev")
            y = rows.completion_pct if not i else 100-rows.damage_pct
            ax.plot(rows.dwell_s, y, color="#8ba1ac", lw=1.6, ls=style, zorder=1)
            ax.scatter(rows.dwell_s, y, s=size, marker=marker, c=rows.kev.map(colors),
                       edgecolor="white", linewidth=1.2, zorder=3)
        ax.set_xscale("log")
        low, high = data.dwell_s.min(), data.dwell_s.max()
        ticks = [k*10**j for j in range(5) for k in (1, 1.5, 2, 3, 5, 7) if low*.9 <= k*10**j <= high*1.1]
        ax.set_xticks(ticks[::max(1, int(np.ceil(len(ticks)/7)))])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.margins(x=.08, y=.12)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    return fig


def impact(folder):
    data = pd.read_csv(folder / "offset_scan.csv")
    runs = json.loads((folder / "recoil_summary.json").read_text(encoding="utf-8"))["runs"]
    fig = page("Moving the beam changes which carbon receives the dose",
               "60 keV   /   Positive offsets move away from the shared carbon   /   Rate model and separate impact simulations",
               "The impact scan uses eight paired seeds per focus and an 8 ms dwell. Dashed recoil traces show the zero-impulse controls for each force field.")
    a = axes(fig, [.074, .205, .23, .53], "Local hazards relative to center", "Offset from aimed carbon (Å)")
    for metric, color, label in [("target_ex_s", TEAL, "Target exchange"),
                                  ("shared_ko_s", ORANGE, "Shared C knock-on")]:
        base = data.loc[np.isclose(data.offset_A, 0), metric].iloc[0]
        a.plot(data.offset_A, data[metric]/base, color=color, marker="o", lw=2, label=label)
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.set_ylim(0, a.get_ylim()[1]*1.3)
    key(a)
    b = axes(fig, [.38, .205, .23, .53], "Target rate / total knock-on rate", "Offset from aimed carbon (Å)")
    b.plot(data.offset_A, data.selectivity, lw=2, marker="o", color=BLUE)
    b.set_ylim(bottom=0)
    b.text(.03, .96, f"Impact MD · classified trials\n"
           f"{data.impact_exchanges.sum()}/{data.exchange_classified.sum()} exchanges   "
           f"{data.impact_damage.sum()}/{data.damage_classified.sum()} damaged",
           transform=b.transAxes, ha="left", va="top", fontsize=9.5, color=MUTED,
           bbox={"facecolor": "white", "edgecolor": "none"})
    b.set_ylim(top=b.get_ylim()[1]*1.35)
    c = axes(fig, [.69, .205, .27, .53], "Struck carbon displacement (Å)", "Time after impulse (fs)")
    for run in runs:
        tersoff = run["potential"] == "tersoff"
        name = "Tersoff" if tersoff else "Erhart–Albe"
        c.plot(run["time_fs"], run["carbon_displacement_A"], color=TEAL if tersoff else PURPLE,
               ls="--" if run["control"] else "-", lw=2, label=None if run["control"] else name)
    c.set_ylim(bottom=-.03, top=c.get_ylim()[1]*1.3)
    key(c)
    return fig


def plot(folder=OUT):
    for name, builder in (("mechanism", mechanism), ("physical_benchmark", benchmark),
                          ("voltage_pareto", voltage), ("impact_recoil", impact)):
        builder(folder).savefig(folder / f"{name}.png", dpi=155)


if __name__ == "__main__":
    plot()
