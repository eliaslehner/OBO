"""Publication-quality matplotlib figures for AtomFab Challenge 3.18 (Y target).

All plotting helpers accept pandas DataFrames (from compare.py CSV/JSON outputs)
or lists of dicts, use a consistent colorblind-safe Okabe-Ito-inspired palette,
and save high-DPI PNG figures when ``save_path`` is provided.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd

# Colorblind-safe palette (Okabe-Ito inspired)
PALETTE = {
    "dose_q": "#0072B2",      # deep blue
    "route_q": "#009E73",     # bluish green
    "joint_sarsa": "#CC79A7", # reddish purple
    "exposure": "#E69F00",    # orange
    "fixed_two": "#222222",   # charcoal
    "planner_two": "#56B4E9", # sky blue
    "greedy": "#7F7F7F",      # neutral gray
    "dose_aware": "#D55E00",  # vermillion
    "random": "#BBBBBB",      # light gray
}

REWARD_COLORS = {
    "shaped": "#0072B2",
    "sparse": "#E69F00",
    "damage8": "#D55E00",
}

REWARD_MARKERS = {
    "shaped": "o",
    "sparse": "s",
    "damage8": "^",
    "none": "D",
    "": "D",
}

REWARD_LABELS = {
    "shaped": "Shaped (damage −4)",
    "sparse": "Sparse (+1 complete)",
    "damage8": "Damage-8 (damage −8)",
    "none": "Control",
    "": "Control",
}

TARGET_LABELS = {
    "y": "Y (sensitive: 4)",
    "y-risk": "Y-risk (sensitive: 4, 11)",
}


def apply_publication_style() -> None:
    """Apply clean, minimal publication styling without global state leaks."""
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 220,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    })


def _to_frame(data: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return pd.DataFrame(list(data))


def _save_if_requested(fig: plt.Figure, save_path: str | Path | None) -> None:
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", dpi=220)


def _normalize_summary_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names so plots work with both per-seed and aggregated tables."""
    out = _to_frame(df)
    if out.empty:
        return out

    # Standardize identifier columns
    if "model" not in out.columns:
        if "method" in out.columns:
            out["model"] = out["method"].astype(str)
        elif "policy" in out.columns:
            out["model"] = out["policy"].astype(str)
    if "reward" not in out.columns:
        out["reward"] = ""
    out["reward"] = out["reward"].fillna("").astype(str)
    if "target" not in out.columns:
        out["target"] = "y"

    # Standardize metric columns to percentages for completion/damage
    for rate_col, pct_col in (
        ("completion_rate", "completion_pct"),
        ("damage_rate", "damage_pct"),
        ("damage_free_completion_rate", "damage_free_pct"),
    ):
        if pct_col not in out.columns and rate_col in out.columns:
            vals = pd.to_numeric(out[rate_col], errors="coerce")
            non_null = vals.dropna()
            max_val = float(non_null.max()) if not non_null.empty else 0.0
            out[pct_col] = vals * 100.0 if max_val <= 1.0001 else vals
        elif pct_col in out.columns:
            out[pct_col] = pd.to_numeric(out[pct_col], errors="coerce")

    for src, dst in (
        ("actions_mean", "actions"),
        ("exposure_mean", "exposure"),
        ("accuracy_mean", "accuracy_pct"),
        ("mean_actions", "actions"),
        ("mean_exposure", "exposure"),
    ):
        if dst not in out.columns and src in out.columns:
            out[dst] = pd.to_numeric(out[src], errors="coerce")

    return out


def _label_for_row(model: str, reward: str) -> str:
    if reward and reward not in ("none", "control", "baseline", "comparator"):
        return f"{model} ({reward})"
    return model


def _color_for_model(model: str) -> str:
    return PALETTE.get(model, "#4C72B0")


def plot_target_lattices(
    designs: Mapping[str, Any],
    *,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot side-by-side graphene lattice schematics for ``y`` and ``y-risk``."""
    from atomfab_gym.environments.lattice import Lattice
    from atomfab_gym.visualization.report_html import lattice_projection

    apply_publication_style()
    items = list(designs.items())
    fig, axes = plt.subplots(1, len(items), figsize=(5.2 * len(items), 4.2), layout="constrained")
    if len(items) == 1:
        axes = [axes]

    for ax, (key, design) in zip(axes, items):
        lattice = Lattice(design.nx, design.ny)
        xy, edges = lattice_projection(lattice)
        target_mask = np.zeros(len(xy), dtype=bool)
        target_mask[list(design.target)] = True

        ax.add_collection(LineCollection(xy[edges], colors="#CBD2D9", linewidths=1.1, zorder=0))
        target_edges = edges[target_mask[edges].all(axis=1)]
        if len(target_edges):
            ax.add_collection(LineCollection(xy[target_edges], colors="#0072B2", linewidths=3.0, zorder=1))

        ax.scatter(*xy[~target_mask].T, color="#6B7280", s=55, label="Carbon (C)", zorder=2)
        ax.scatter(*xy[target_mask].T, color="#0072B2", s=95, label="Target Si", zorder=3)
        if design.protected:
            ax.scatter(
                *xy[list(design.protected)].T,
                marker="s",
                s=175,
                facecolor="none",
                edgecolor="#775090",
                linewidths=1.8,
                label="Protected C",
                zorder=4,
            )
        if design.sensitive:
            ax.scatter(
                *xy[list(design.sensitive)].T,
                marker="D",
                s=175,
                facecolor="none",
                edgecolor="#D55E00",
                linewidths=1.8,
                label="Sensitive site",
                zorder=4,
            )
        for site, pos in enumerate(xy):
            ax.annotate(str(site), pos, xytext=(4, 4), textcoords="offset points", fontsize=7.5, color="#1F2937")

        ax.set_title(TARGET_LABELS.get(key, design.name))
        ax.set_aspect("equal")
        ax.set_xlabel("x (Å)")
        ax.set_ylabel("y (Å)")
        ax.grid(False)
        ax.margins(x=0.14, y=0.12)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4)
    _save_if_requested(fig, save_path)
    return fig


def plot_completion_vs_damage(
    summary_df: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    target: str = "y",
    title: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot exact completion (%) vs damage rate (%) trade-off across policies.

    When multiple seeds are present per (model, reward), plots the mean marker
    with min–max horizontal/vertical range bars.
    """
    apply_publication_style()
    df = _normalize_summary_df(summary_df)
    sub = df[df["target"] == target].copy()
    if sub.empty:
        raise ValueError(f"No rows found for target={target!r}")

    fig, ax = plt.subplots(figsize=(7.6, 5.2), layout="constrained")
    grouped = sub.groupby(["model", "reward"], dropna=False)

    for (model, reward), grp in grouped:
        comp = grp["completion_pct"].dropna()
        dmg = grp["damage_pct"].dropna()
        if comp.empty or dmg.empty:
            continue
        x_mean, y_mean = float(dmg.mean()), float(comp.mean())
        color = _color_for_model(str(model))
        marker = REWARD_MARKERS.get(str(reward), "o")
        label = _label_for_row(str(model), str(reward))

        if len(grp) > 1:
            xerr = [[x_mean - float(dmg.min())], [float(dmg.max()) - x_mean]]
            yerr = [[y_mean - float(comp.min())], [float(comp.max()) - y_mean]]
            ax.errorbar(
                x_mean,
                y_mean,
                xerr=xerr,
                yerr=yerr,
                fmt="none",
                ecolor=color,
                elinewidth=1.2,
                alpha=0.55,
                capsize=2.5,
                zorder=2,
            )

        is_ref = str(model) in ("fixed_two", "planner_two")
        ax.scatter(
            x_mean,
            y_mean,
            s=115 if is_ref else 85,
            color=color,
            marker="*" if str(model) == "fixed_two" else marker,
            edgecolors="white",
            linewidths=0.8,
            zorder=4 if is_ref else 3,
            label=label,
        )
        ax.annotate(
            label,
            (x_mean, y_mean),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=7.8,
            color="#111827",
        )

    ax.set_xlabel("Trials with synthetic damage (% of valid trials; lower is better)")
    ax.set_ylabel("Exact completion (% of all trials; higher is better)")
    ax.set_title(title or f"Completion vs. damage trade-off · {TARGET_LABELS.get(target, target)}")
    ax.set_xlim(left=-2)
    ax.set_ylim(-3, 105)
    ax.text(
        0.02,
        0.96,
        "← Better (higher completion, lower damage)",
        transform=ax.transAxes,
        fontsize=8,
        color="#374151",
        va="top",
    )
    _save_if_requested(fig, save_path)
    return fig


def plot_reward_ablation(
    summary_df: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    model_name: str,
    target: str = "y",
    rewards: Sequence[str] = ("shaped", "sparse", "damage8"),
    reference_model: str = "fixed_two",
    title: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Compare shaped, sparse, and damage8 across seeds for one model family."""
    apply_publication_style()
    df = _normalize_summary_df(summary_df)
    sub = df[(df["target"] == target) & (df["model"] == model_name)].copy()
    ref = df[(df["target"] == target) & (df["model"] == reference_model)].copy()

    metrics = [
        ("completion_pct", "Exact completion (%)"),
        ("damage_pct", "Trials with damage (%)"),
        ("actions", "Mean beam actions"),
        ("exposure", "Mean exposure (units)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6), layout="constrained")
    x_pos = np.arange(len(rewards))

    for ax, (col, ylabel) in zip(axes, metrics):
        means = []
        for idx, rew in enumerate(rewards):
            vals = sub[sub["reward"] == rew][col].dropna().to_numpy(dtype=float)
            mean_val = float(np.mean(vals)) if len(vals) else np.nan
            means.append(mean_val)
            color = REWARD_COLORS.get(rew, "#4C72B0")
            if np.isfinite(mean_val):
                ax.bar(idx, mean_val, width=0.56, color=color, alpha=0.35, edgecolor=color, linewidth=1.2, zorder=2)
            if len(vals):
                jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else np.array([0.0])
                ax.scatter(
                    np.full(len(vals), idx, dtype=float) + jitter,
                    vals,
                    color=color,
                    s=36,
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=4,
                )

        if not ref.empty and col in ref.columns and ref[col].notna().any():
            ref_val = float(ref[col].dropna().mean())
            ax.axhline(ref_val, color=PALETTE.get(reference_model, "#222222"), linestyle="--", linewidth=1.3, zorder=3)
            ax.text(
                len(rewards) - 0.45,
                ref_val,
                f" {reference_model}",
                fontsize=7.5,
                va="bottom",
                ha="right",
                color="#111827",
            )

        ax.set_xticks(x_pos, [rew for rew in rewards])
        ax.set_ylabel(ylabel)
        if col in ("completion_pct", "damage_pct"):
            ax.set_ylim(0, 105)

    fig.suptitle(
        title or f"Reward ablation for {model_name} across seeds · {TARGET_LABELS.get(target, target)}",
        fontweight="bold",
        fontsize=11,
    )
    _save_if_requested(fig, save_path)
    return fig


def plot_paired_vs_fixed_two(
    paired_stats: Mapping[str, Any] | pd.DataFrame,
    *,
    candidate_label: str = "Selected policy",
    target: str = "y",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot paired differences vs fixed_two on jointly completed episodes + outcome breakdown.

    ``paired_stats`` may be either:
    - A dict containing keys:
      ``action_diffs`` (candidate - fixed_two on jointly completed trials),
      ``exposure_diffs`` (candidate - fixed_two on jointly completed trials),
      ``both_completed``, ``only_candidate_completed``, ``only_fixed_two_completed``,
      ``neither_completed``, and optional ``completion_diff_ci`` = (mean, lo, hi).
    - Or a DataFrame of per-episode paired rows with columns
      ``cand_complete``, ``ref_complete``, ``cand_actions``, ``ref_actions``,
      ``cand_exposure``, ``ref_exposure``.
    """
    apply_publication_style()
    if isinstance(paired_stats, pd.DataFrame):
        df = paired_stats
        both_mask = df["cand_complete"].astype(bool) & df["ref_complete"].astype(bool)
        only_c = int((df["cand_complete"].astype(bool) & ~df["ref_complete"].astype(bool)).sum())
        only_r = int((~df["cand_complete"].astype(bool) & df["ref_complete"].astype(bool)).sum())
        neither = int((~df["cand_complete"].astype(bool) & ~df["ref_complete"].astype(bool)).sum())
        both_n = int(both_mask.sum())
        action_diffs = (df.loc[both_mask, "cand_actions"] - df.loc[both_mask, "ref_actions"]).to_numpy(dtype=float)
        exposure_diffs = (df.loc[both_mask, "cand_exposure"] - df.loc[both_mask, "ref_exposure"]).to_numpy(dtype=float)
        ci = None
    else:
        action_diffs = np.asarray(paired_stats.get("action_diffs", []), dtype=float)
        exposure_diffs = np.asarray(paired_stats.get("exposure_diffs", []), dtype=float)
        both_n = int(paired_stats.get("both_completed", len(action_diffs)))
        only_c = int(paired_stats.get("only_candidate_completed", 0))
        only_r = int(paired_stats.get("only_fixed_two_completed", 0))
        neither = int(paired_stats.get("neither_completed", 0))
        ci = paired_stats.get("completion_diff_ci")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), layout="constrained")

    # Panel 1: Action differences on jointly completed trials
    ax = axes[0]
    if len(action_diffs):
        lo, hi = int(np.floor(action_diffs.min())), int(np.ceil(action_diffs.max()))
        bins = np.arange(lo - 0.5, hi + 1.5, 1.0)
        ax.hist(action_diffs, bins=bins, color="#0072B2", alpha=0.72, edgecolor="white")
        ax.axvline(0.0, color="#111827", linestyle="--", linewidth=1.1)
        ax.axvline(float(np.mean(action_diffs)), color="#D55E00", linewidth=2.0, label=f"Mean Δ = {np.mean(action_diffs):+.2f}")
        ax.legend(loc="upper right")
    else:
        ax.text(0.5, 0.5, "No jointly completed trials", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(f"Actions ({candidate_label} − fixed_two)")
    ax.set_ylabel("Jointly completed trials")
    ax.set_title(f"Paired actions (n={both_n})")

    # Panel 2: Exposure differences on jointly completed trials
    ax = axes[1]
    if len(exposure_diffs):
        lo, hi = int(np.floor(exposure_diffs.min())), int(np.ceil(exposure_diffs.max()))
        bins = np.arange(lo - 0.5, hi + 1.5, 1.0)
        ax.hist(exposure_diffs, bins=bins, color="#009E73", alpha=0.72, edgecolor="white")
        ax.axvline(0.0, color="#111827", linestyle="--", linewidth=1.1)
        ax.axvline(float(np.mean(exposure_diffs)), color="#D55E00", linewidth=2.0, label=f"Mean Δ = {np.mean(exposure_diffs):+.2f}")
        ax.legend(loc="upper right")
    else:
        ax.text(0.5, 0.5, "No jointly completed trials", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(f"Exposure units ({candidate_label} − fixed_two)")
    ax.set_ylabel("Jointly completed trials")
    ax.set_title(f"Paired exposure (n={both_n})")

    # Panel 3: Paired completion contingency
    ax = axes[2]
    cats = ["Both\ncomplete", f"Only\n{candidate_label}", "Only\nfixed_two", "Neither"]
    counts = [both_n, only_c, only_r, neither]
    colors = ["#009E73", "#0072B2", "#D55E00", "#9CA3AF"]
    bars = ax.bar(range(4), counts, color=colors, alpha=0.82, width=0.6)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, count + max(counts, default=1) * 0.02, str(count), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(4), cats, fontsize=8)
    ax.set_ylabel("Episodes")
    subtitle = "Completion pairing"
    if ci is not None:
        mean_d, lo_d, hi_d = ci
        subtitle += f"\nΔrate = {100*mean_d:+.1f} pp [{100*lo_d:+.1f}, {100*hi_d:+.1f}]"
    ax.set_title(subtitle)

    fig.suptitle(
        f"Paired comparison: {candidate_label} vs. fixed_two · {TARGET_LABELS.get(target, target)}",
        fontweight="bold",
        fontsize=11,
    )
    _save_if_requested(fig, save_path)
    return fig


def plot_target_sensitivity_impact(
    summary_df: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    policies: Sequence[tuple[str, str]] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Compare ``y`` vs ``y-risk`` exact completion and damage rates side by side."""
    apply_publication_style()
    df = _normalize_summary_df(summary_df)

    if policies is None:
        pairs = (
            df[["model", "reward"]]
            .drop_duplicates()
            .sort_values(["model", "reward"])
            .itertuples(index=False, name=None)
        )
        policies = list(pairs)

    labels = [_label_for_row(m, r) for m, r in policies]
    y_pos = np.arange(len(policies))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(11.5, max(3.8, 0.45 * len(policies) + 1.5)), sharey=True, layout="constrained")

    for ax, col, xlabel in zip(
        axes,
        ("completion_pct", "damage_pct"),
        ("Exact completion (%)", "Trials with synthetic damage (%)"),
    ):
        for offset, target, color in ((-width / 2, "y", "#0072B2"), (width / 2, "y-risk", "#D55E00")):
            vals, lo_err, hi_err = [], [], []
            for m, r in policies:
                grp = df[(df["target"] == target) & (df["model"] == m) & (df["reward"] == r)][col].dropna()
                if grp.empty:
                    vals.append(0.0)
                    lo_err.append(0.0)
                    hi_err.append(0.0)
                else:
                    mean_v = float(grp.mean())
                    vals.append(mean_v)
                    lo_err.append(mean_v - float(grp.min()))
                    hi_err.append(float(grp.max()) - mean_v)
            ax.barh(
                y_pos + offset,
                vals,
                height=width,
                color=color,
                alpha=0.8,
                label=TARGET_LABELS.get(target, target),
                xerr=[lo_err, hi_err] if any(lo_err) or any(hi_err) else None,
                ecolor="#374151",
                error_kw={"elinewidth": 1.0, "capsize": 2.0},
            )
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, 105)

    axes[0].set_yticks(y_pos, labels)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right")
    fig.suptitle(
        title or "Impact of adding sensitive site 11 (Y vs. Y-risk)",
        fontweight="bold",
        fontsize=11,
    )
    _save_if_requested(fig, save_path)
    return fig


def plot_episode_comparison(
    candidate_ep: Mapping[str, Any],
    baseline_ep: Mapping[str, Any],
    *,
    candidate_label: str = "Selected policy",
    baseline_label: str = "fixed_two",
    title: str | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot step-by-step exposure and event trajectories from the same starting configuration."""
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), layout="constrained")

    for ep, label, color, marker in (
        (candidate_ep, candidate_label, "#0072B2", "o"),
        (baseline_ep, baseline_label, "#222222", "s"),
    ):
        frames = ep["frames"]
        steps = np.arange(len(frames))
        exposures = [f["exposure"] for f in frames]
        rem_exp = [f["remaining_exposure"] for f in frames]
        step_doses = [f.get("requested_exposure", 0) or 0 for f in frames[1:]]

        axes[0].plot(steps, exposures, marker=marker, color=color, linewidth=1.8, markersize=5, label=label)
        for idx, frame in enumerate(frames[1:], start=1):
            ev = frame.get("event", "")
            if ev == "damage":
                axes[0].scatter(idx, frame["exposure"], color="#D55E00", marker="X", s=110, zorder=5)
                axes[0].annotate("damage", (idx, frame["exposure"]), xytext=(4, 5), textcoords="offset points", fontsize=7.5, color="#D55E00")
            elif ev == "unintended":
                axes[0].annotate("slip", (idx, frame["exposure"]), xytext=(4, -10), textcoords="offset points", fontsize=7.2, color="#6B7280")

        if step_doses:
            offset = -0.18 if label == candidate_label else 0.18
            axes[1].bar(
                np.arange(1, len(step_doses) + 1) + offset,
                step_doses,
                width=0.34,
                color=color,
                alpha=0.8,
                label=label,
            )

    axes[0].set_xlabel("Action step")
    axes[0].set_ylabel("Cumulative exposure (units)")
    axes[0].set_title("Cumulative exposure & key events")
    axes[0].legend(loc="upper left")

    axes[1].set_xlabel("Action step")
    axes[1].set_ylabel("Requested dose level (1–3)")
    axes[1].set_yticks([1, 2, 3])
    axes[1].set_ylim(0, 3.6)
    axes[1].set_title("Per-step dose selection")
    axes[1].legend(loc="upper right")

    init_sites = candidate_ep.get("initial", [])
    ep_seed = candidate_ep.get("episode_seed", "")
    fig.suptitle(
        title or f"Episode comparison from start {init_sites} (seed {ep_seed})",
        fontweight="bold",
        fontsize=10.5,
    )
    _save_if_requested(fig, save_path)
    return fig


def generate_all_figures(
    summary_df: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    output_dir: str | Path,
    selected_model: str | None = None,
    selected_reward: str | None = None,
    paired_by_target: Mapping[str, Mapping[str, Any] | pd.DataFrame] | None = None,
    designs: Mapping[str, Any] | None = None,
    example_episodes: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any]]] | None = None,
) -> dict[str, Path]:
    """Generate the standard figure suite and return a mapping of name -> file path."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    df = _normalize_summary_df(summary_df)

    if designs:
        p = out / "fig_targets.png"
        fig = plot_target_lattices(designs, save_path=p)
        plt.close(fig)
        saved["targets"] = p

    for target in ("y", "y-risk"):
        if not df.empty and target in set(df["target"]):
            p = out / f"fig_tradeoff_{target}.png"
            fig = plot_completion_vs_damage(df, target=target, save_path=p)
            plt.close(fig)
            saved[f"tradeoff_{target}"] = p

    if selected_model and not df.empty:
        for target in ("y", "y-risk"):
            if target in set(df["target"]) and not df[(df["target"] == target) & (df["model"] == selected_model)].empty:
                p = out / f"fig_reward_ablation_{selected_model}_{target}.png"
                fig = plot_reward_ablation(df, model_name=selected_model, target=target, save_path=p)
                plt.close(fig)
                saved[f"reward_ablation_{target}"] = p

    if not df.empty and {"y", "y-risk"}.issubset(set(df["target"])):
        p = out / "fig_sensitivity_impact.png"
        fig = plot_target_sensitivity_impact(df, save_path=p)
        plt.close(fig)
        saved["sensitivity_impact"] = p

    if paired_by_target:
        cand_label = f"{selected_model} ({selected_reward})" if selected_model and selected_reward else "Selected policy"
        for target, stats in paired_by_target.items():
            p = out / f"fig_paired_{target}.png"
            fig = plot_paired_vs_fixed_two(stats, candidate_label=cand_label, target=target, save_path=p)
            plt.close(fig)
            saved[f"paired_{target}"] = p

    if example_episodes:
        cand_label = f"{selected_model} ({selected_reward})" if selected_model and selected_reward else "Selected policy"
        for name, (cand_ep, ref_ep) in example_episodes.items():
            p = out / f"fig_episode_{name}.png"
            fig = plot_episode_comparison(cand_ep, ref_ep, candidate_label=cand_label, save_path=p)
            plt.close(fig)
            saved[f"episode_{name}"] = p

    return saved
