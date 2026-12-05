"""Dataset statistics plots for the prepared PROTEAS lesion trajectories.

Reads the outputs of prepare_proteas.py (index.json, trajectories.csv) and
writes figures to data/further_datasets/PROTEAS_processed/plots/stats/:

    1_trajectory_lengths.png   scans per trajectory (all scans vs growth phase)
    2_growth_lines.png         volume over time per lesion (absolute, relative to first scan)
    3_scan_dates.png           when scans happen: weeks since the case baseline,
                               per-case timelines and intervals between scans
    4_volumes.png              lesion volume distribution per scan

Usage (from anywhere):
    python experiments/13_further_dataset/plot_proteas_stats.py
"""
import ast
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_ROOT)

OUT = Path("data/further_datasets/PROTEAS_processed")
STATS = OUT / "plots" / "stats"
MIN_GROWTH_SCANS = 4

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, LIGHT_GREY, TEXT2 = "#9c9c9c", "#d9d9d9", "#666666"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": "#191919",
    "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": "#efefef", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10, "legend.frameon": False,
})


def load():
    index = json.loads((OUT / "index.json").read_text())["cases"]
    table = pd.read_csv(OUT / "trajectories.csv")
    for col in ("dates", "weeks", "timepoints", "volumes_cm3", "growth_dates", "growth_weeks"):
        table[col] = table[col].apply(ast.literal_eval)
    return index, table


def _growth(row):
    keep = [d in set(row["growth_dates"]) for d in row["dates"]]
    w = [x for x, k in zip(row["weeks"], keep) if k]
    v = [x for x, k in zip(row["volumes_cm3"], keep) if k]
    return w, v


def plot_lengths(table):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    lengths = np.arange(1, max(6, table["n_scans"].max()) + 1)
    all_counts = table["n_scans"].value_counts().reindex(lengths, fill_value=0)
    growth_counts = table["n_growth_scans"].value_counts().reindex(lengths, fill_value=0)
    width = 0.38
    ax = axes[0]
    b1 = ax.bar(lengths - width / 2 - 0.01, all_counts.values, width, color=BLUE, label="all scans of trajectory")
    b2 = ax.bar(lengths + width / 2 + 0.01, growth_counts.values, width, color=ORANGE, label="growth phase only")
    for bars in (b1, b2):
        for b in bars:
            if b.get_height():
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, int(b.get_height()),
                        ha="center", va="bottom", fontsize=8, color=TEXT2)
    ax.axvline(MIN_GROWTH_SCANS - 0.5, color=GREY, ls="--", lw=1)
    ax.text(MIN_GROWTH_SCANS - 0.4, ax.get_ylim()[1] * 0.95, f"usable for embedding (≥{MIN_GROWTH_SCANS} growth scans)",
            fontsize=8, color=TEXT2, va="top")
    ax.set_xticks(lengths)
    ax.set_xlabel("scans per lesion trajectory")
    ax.set_ylabel("lesion trajectories")
    ax.set_title(f"Trajectory lengths ({len(table)} trajectories, {table['patient_id'].nunique()} cases)", loc="left")
    ax.legend(loc="upper left", fontsize=8)

    # duration of trajectories in weeks
    ax = axes[1]
    span_all = table["weeks"].apply(lambda w: w[-1] - w[0])
    span_growth = table.apply(lambda r: _growth(r)[0][-1] - _growth(r)[0][0], axis=1)
    bins = np.arange(0, max(span_all.max(), 1) + 10, 8)
    ax.hist(span_all, bins=bins, color=BLUE, alpha=0.85, label="all scans", rwidth=0.92)
    ax.hist(span_growth, bins=bins, color=ORANGE, alpha=0.75, label="growth phase", rwidth=0.6)
    ax.set_xlabel("time covered by trajectory (weeks, first to last scan)")
    ax.set_ylabel("lesion trajectories")
    ax.set_title("Trajectory durations", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(STATS / "1_trajectory_lengths.png", dpi=130)
    plt.close(fig)


def plot_growth(table):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    usable = table["usable_for_embedding"]
    for ax, relative in zip(axes[:2], (False, True)):
        for _, r in table.iterrows():
            w, v = np.array(r["weeks"]), np.array(r["volumes_cm3"])
            gw, gv = map(np.array, _growth(r))
            base = v[0] if relative else 1.0
            ax.plot(w, v / base, "-", color=LIGHT_GREY, lw=1, zorder=1)
            color = ORANGE if r["usable_for_embedding"] else BLUE
            alpha = 1.0 if r["usable_for_embedding"] else 0.45
            ax.plot(gw, gv / base, "o-", color=color, lw=1.6 if r["usable_for_embedding"] else 1, ms=3, alpha=alpha, zorder=2)
        ax.set_yscale("log")
        ax.set_xlabel("weeks since case baseline")
        ax.set_ylabel("volume / volume at first scan" if relative else "lesion volume [cm³]")
        if relative:
            ax.axhline(1, color=GREY, lw=1, ls="--")
        ax.set_title(("Relative growth" if relative else "Growth lines") + " (log scale)", loc="left")
    handles = [
        plt.Line2D([], [], color=LIGHT_GREY, lw=1.5, label="all scans"),
        plt.Line2D([], [], color=BLUE, marker="o", ms=4, alpha=0.6, label=f"growth phase (<{MIN_GROWTH_SCANS} scans)"),
        plt.Line2D([], [], color=ORANGE, marker="o", ms=4, label=f"growth phase, usable ({usable.sum()})"),
    ]
    axes[0].legend(handles=handles, fontsize=8, loc="lower right")

    # change between consecutive scans (all scans), per week
    ax = axes[2]
    rates, colors = [], []
    for _, r in table.iterrows():
        w, v = np.array(r["weeks"]), np.array(r["volumes_cm3"])
        rates.extend(np.log2(v[1:] / v[:-1]) / np.diff(w) * 4.345)  # per month
    rates = np.array(rates)
    bins = np.linspace(-1.5, 1.5, 41)
    ax.hist(np.clip(rates, bins[0], bins[-1]), bins=bins, color=BLUE, rwidth=0.9)
    ax.axvline(0, color=GREY, lw=1, ls="--")
    ax.set_xlabel("log₂ volume change per month between consecutive scans (clipped ±1.5)")
    ax.set_ylabel("scan pairs")
    ax.set_title(f"Growth rates: {np.mean(rates > 0):.0%} of {len(rates)} intervals grow", loc="left")
    fig.tight_layout()
    fig.savefig(STATS / "2_growth_lines.png", dpi=130)
    plt.close(fig)


def plot_dates(index, table):
    fig = plt.figure(figsize=(17, 9))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.35)

    # per-case timelines
    ax = fig.add_subplot(grid[:, 0])
    cases = sorted(index, key=lambda c: (index[c]["weeks"][-1], c))
    tp_names = ["baseline", "fu1", "fu2", "fu3", "fu4", "fu5"]
    nominal = {"baseline": 0, "fu1": 6, "fu2": 13, "fu3": 26, "fu4": 39, "fu5": 52}
    tp_colors = dict(zip(tp_names, ["#191919", BLUE, ORANGE, AQUA, "#f2a600", "#6a4ce2"]))
    n_traj = table.groupby("case").size()
    for y, c in enumerate(cases):
        e = index[c]
        ax.plot([0, e["weeks"][-1]], [y, y], color=LIGHT_GREY, lw=1, zorder=1)
        for tp, w in zip(e["timepoints"], e["weeks"]):
            ax.scatter(w, y, s=26, color=tp_colors[tp], zorder=2, edgecolor="white", linewidth=0.8)
        ax.text(e["weeks"][-1] + 2, y, f"{n_traj.get(c, 0)} traj.", va="center", fontsize=7, color=TEXT2)
    for tp, w in nominal.items():
        ax.axvline(w, color=tp_colors[tp], lw=0.8, ls=":", alpha=0.7)
    ax.set_yticks(range(len(cases)), cases, fontsize=7)
    ax.set_xlabel("weeks since case baseline (dotted: nominal protocol 0/6 w, 3/6/9/12 months)")
    ax.set_title(f"Scan timelines of the {len(cases)} indexed cases", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Line2D([], [], ls="", marker="o", color=tp_colors[t], label=t) for t in tp_names],
              fontsize=8, loc="lower right", ncol=2)

    # histogram of scan dates since first date, per timepoint label
    ax = fig.add_subplot(grid[0, 1])
    all_weeks = {tp: [w for e in index.values() for t, w in zip(e["timepoints"], e["weeks"]) if t == tp] for tp in tp_names}
    bins = np.arange(0, max(max(v) for v in all_weeks.values() if v) + 6, 4)
    ax.hist([all_weeks[t] for t in tp_names[1:]], bins=bins, stacked=True,
            color=[tp_colors[t] for t in tp_names[1:]], label=tp_names[1:], rwidth=0.9)
    ax.set_xlabel("weeks since case baseline")
    ax.set_ylabel("follow-up scans")
    ax.set_title(f"Follow-up scan dates ({sum(len(v) for v in all_weeks.values())} scans incl. baselines)", loc="left")
    ax.legend(fontsize=8)

    # intervals between consecutive scans
    ax = fig.add_subplot(grid[1, 1])
    gaps = np.concatenate([np.diff(e["weeks"]) for e in index.values()])
    ax.hist(gaps, bins=np.arange(0, gaps.max() + 3, 2), color=BLUE, rwidth=0.9)
    ax.axvline(np.median(gaps), color=GREY, ls="--", lw=1)
    ax.text(np.median(gaps) + 0.5, ax.get_ylim()[1] * 0.95, f"median {np.median(gaps):.0f} weeks", fontsize=8, color=TEXT2, va="top")
    ax.set_xlabel("weeks between consecutive scans of a case")
    ax.set_ylabel("scan intervals")
    ax.set_title("Scan intervals", loc="left")
    fig.savefig(STATS / "3_scan_dates.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_volumes(table):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    vols = np.concatenate(table["volumes_cm3"].values)
    first = table["volumes_cm3"].apply(lambda v: v[0]).values
    bins = np.logspace(np.log10(max(vols.min(), 1e-3)), np.log10(vols.max()), 30)
    axes[0].hist(vols, bins=bins, color=BLUE, rwidth=0.9, label="all scans")
    axes[0].hist(first, bins=bins, color=ORANGE, rwidth=0.5, label="first scan of trajectory")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("lesion volume [cm³]")
    axes[0].set_ylabel("count")
    axes[0].set_title(f"Lesion volumes (median {np.median(vols):.2f} cm³)", loc="left")
    axes[0].legend(fontsize=8)
    # equivalent-sphere diameter in mm, relevant for the ±10 cm model cube
    diam = 2 * (3 * vols * 1000 / (4 * np.pi)) ** (1 / 3)
    axes[1].hist(diam, bins=30, color=BLUE, rwidth=0.9)
    axes[1].set_xlabel("equivalent-sphere diameter [mm]")
    axes[1].set_ylabel("scans")
    axes[1].set_title(f"Lesion size (median {np.median(diam):.1f} mm)", loc="left")
    fig.tight_layout()
    fig.savefig(STATS / "4_volumes.png", dpi=130)
    plt.close(fig)


def main():
    STATS.mkdir(parents=True, exist_ok=True)
    index, table = load()
    plot_lengths(table)
    plot_growth(table)
    plot_dates(index, table)
    plot_volumes(table)
    print(f"Plots written to {STATS}")


if __name__ == "__main__":
    main()
