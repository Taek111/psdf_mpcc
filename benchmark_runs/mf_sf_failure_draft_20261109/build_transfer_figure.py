"""Exploratory signature sensitivity, using reviewed offline geometry counts."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_outcome_figure import wilson

OUT = Path(__file__).resolve().parent
data = pd.read_csv(OUT / "geometry_agent/direct_transfer_threshold_sensitivity.csv")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
for ax, eta in zip(axes, [.05, .1, .2]):
    for method, color, marker, label in [
            ("cc_sf", "#CB6236", "o", "CC-SF"),
            ("cc_mf", "#38699A", "s", "CC-MF")]:
        group = data[(data.epsilon_mm.eq(eta)) & data.method.eq(method)].sort_values("don")
        x, y = group.don.to_numpy(), 100*group["count"].to_numpy()/group.n.to_numpy()
        bounds = np.array([wilson(k, n) for k, n in zip(group["count"], group.n)])*100
        if eta == .1:
            ax.fill_between(x, bounds[:, 0], bounds[:, 1], color=color, alpha=.12, linewidth=0)
        ax.plot(x, y, color=color, marker=marker, ms=4, lw=1.6, label=label,
                linestyle="-" if method == "cc_sf" else "--")
    ax.set_title(f"Distance-change threshold = {eta:g} mm", fontsize=10, pad=10)
    ax.set_xticks([.70, .75, .80, .85, .87])
    ax.set_xlim(.695, .875)
    ax.set_xlabel("DoN")
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(axis="y", color="#E7E7E7", linewidth=.6)
axes[0].set_ylabel("Guard failures with geometric transfer\n(% of all 50 trials)")
axes[1].legend(loc="upper left", frameon=False)
fig.subplots_adjust(left=.075, right=.985, top=.82, bottom=.24, wspace=.14)
fig.suptitle("Exploratory terminal geometric-transfer signature", y=.98, fontsize=13)
fig.text(.075, .055, "One interval immediately before first guard; distinct nearest hazard changes while old clearance rises and new clearance falls.\n"
         "Middle panel: Wilson 95% intervals. Successful-run switching was not scanned; these are failure-associated rates, not total switch rates.\n"
         "At DoN 0.86 the SF/MF ordering reverses at 0.2 mm. This signature does not identify the optimizer's active feature.",
         fontsize=8.6, va="bottom", color="#444444")
for ext in ["png", "pdf", "svg"]:
    fig.savefig(OUT / f"figures/terminal_transfer_sensitivity.{ext}", dpi=220)
plt.close(fig)
print("Saved terminal transfer sensitivity figure.")
