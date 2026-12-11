"""
2D heatmap of the 146 selected lesions: x = span (last scan - first scan, days),
y = growth strength (last / first growth-phase volume, log scale).
Cell colour = number of lesions in the bin.

Run from the repository root:
    python experiments/16_long_5_day_scans/plot_span_growth_heatmap.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
IN_PATH = HERE / "yale_long_5_scan_trajectories.json"
OUT_PATH = HERE / "span_vs_growth_heatmap.png"

data = json.loads(IN_PATH.read_text(encoding="utf-8"))
span = np.array([r["span_days"] for r in data["lesions"]], dtype=float)
growth = np.array([r["growth_fold"] for r in data["lesions"]], dtype=float)
n = len(span)

fig, ax = plt.subplots(figsize=(9, 6), dpi=150)

x_edges = np.linspace(0, np.ceil(span.max() / 250) * 250, 13)  # 250-day bins
y_edges = np.logspace(np.log10(growth.min() * 0.95), np.log10(growth.max() * 1.05), 13)
counts, _, _ = np.histogram2d(span, growth, bins=[x_edges, y_edges])

mesh = ax.pcolormesh(x_edges, y_edges, counts.T, cmap="Blues", shading="flat",
                     vmin=0, edgecolors="white", linewidth=0.5)
cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
cbar.set_label("number of lesions per bin")
cbar.locator = plt.MaxNLocator(integer=True)
cbar.update_ticks()

ax.scatter(span, growth, s=8, color="black", alpha=0.35, linewidths=0, label="individual lesions")

ax.set_yscale("log")
ax.axhline(1.0, color="0.4", linestyle="--", linewidth=1)
ax.text(x_edges[0] + 40, 1.0, "no change (1x)", va="bottom", ha="left", fontsize=8, color="0.2")
ax.set_xlim(x_edges[0], x_edges[-1])
ax.set_ylim(y_edges[0], y_edges[-1])
ax.set_xlabel("span: last scan - first scan [days]")
ax.set_ylabel("growth strength: last / first growth-phase volume (log scale)")
ax.set_title(f"Span vs growth strength, {n} growing Yale lesions with 5 growth-phase scans")
ax.legend(loc="upper right", frameon=False, fontsize=8)

fig.tight_layout()
fig.savefig(OUT_PATH)
print(f"Wrote {OUT_PATH}")
