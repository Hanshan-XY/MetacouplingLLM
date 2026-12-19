#!/usr/bin/env python
"""The paper's supplementary figures for the fishing example.

Fig. S1: each EEZ's shares of intracoupled, pericoupled and telecoupled catch,
         1950-2014, one ternary panel per region (outputs/indicators_by_eez.csv);
Fig. S2: telecoupled flow share and ENP_T by decade for West Africa and Oceania
         (outputs/decade_regional.csv, written by step 05; skipped without it).

Writes figures/fig_s1_eez_shares.png and figures/fig_s2_decades.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT, FIG = HERE / "outputs", HERE / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "text.color": "#191919"})
BLUE, ORANGE, GRID, MUTED, INK = "#257de0", "#f47230", "#e6e6e6", "#666666", "#191919"
ex = HERE

# ---------------- Fig. S1: EEZ-level shares
ind = pd.read_csv(ex / "outputs" / "indicators_by_eez.csv")
grp = {k: v["grp"] for k, v in json.load(open(ex / "data" / "eez_region.json", encoding="utf-8")).items()}
ind["region"] = ind["focal_system_id"].map(grp)
ind = ind[ind["region"].notna() & (ind["F_total"] > 0)]
reg_order = (pd.read_csv(ex / "outputs" / "regional_indicators.csv").sort_values("TFS", ascending=False)["region"].tolist())


def xy(i, p, t):
    # I at the top, P bottom left, T bottom right
    return p * 0.0 + t * 1.0 + i * 0.5, i * np.sqrt(3) / 2


size = 6 + 60 * np.sqrt(ind["F_total"] / ind["F_total"].max())
fig, axes = plt.subplots(3, 4, figsize=(6.5, 5.4))
for k, ax in enumerate(axes.flat):
    ax.set_aspect("equal")
    ax.axis("off")
    if k >= len(reg_order):
        continue
    region = reg_order[k]
    tri = np.array([xy(1, 0, 0), xy(0, 1, 0), xy(0, 0, 1), xy(1, 0, 0)])
    ax.plot(tri[:, 0], tri[:, 1], color=MUTED, lw=0.8, zorder=1)
    for f in (0.25, 0.5, 0.75):  # light guides at fixed telecoupled shares
        a, b = xy(1 - f, 0, f), xy(0, 1 - f, f)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=GRID, lw=0.6, zorder=0)
    others = ind[ind["region"] != region]
    x, y = xy(others["IFS"].values, others["PFS"].values, others["TFS"].values)
    ax.scatter(x, y, s=4, color="#cfcfcf", lw=0, zorder=2)
    mine = ind[ind["region"] == region]
    x, y = xy(mine["IFS"].values, mine["PFS"].values, mine["TFS"].values)
    ax.scatter(x, y, s=size[mine.index], color=BLUE, alpha=0.85, edgecolor="white", lw=0.6, zorder=3)
    name = {"Africa (West)": "West Africa", "Africa (non-western)": "Africa (non-western)"}.get(region, region)
    ax.set_title(f"{name} ({len(mine)})", fontsize=8.5, color=INK, pad=2)
    ax.text(0.5, np.sqrt(3) / 2 + 0.06, "I", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    ax.text(-0.05, -0.06, "P", ha="right", va="top", fontsize=7.5, color=MUTED)
    ax.text(1.05, -0.06, "T", ha="left", va="top", fontsize=7.5, color=MUTED)
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.14, np.sqrt(3) / 2 + 0.16)
# key in the last panel
ax = axes.flat[-1]
ax.text(0.02, 0.85, "Each panel highlights one\nregion's EEZs; grey points\nare all other EEZs. Point\n"
        "area scales with cumulative\ncatch. Guides mark telecoupled\nshares of 0.25, 0.50, 0.75.\n"
        "I, P, T: intracoupled,\npericoupled, telecoupled catch.", transform=ax.transAxes, va="top",
        fontsize=6.8, color=MUTED, linespacing=1.35)
fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.01, wspace=0.08, hspace=0.25)
fig.savefig(FIG / "fig_s1_eez_shares.png", dpi=300)
plt.close(fig)
print("Wrote figures/fig_s1_eez_shares.png")


# ---------------- Fig. S2: decades (needs step 05)
if not (OUT / "decade_regional.csv").exists():
    print("outputs/decade_regional.csv not found (run step 05); skipping Fig. S2.")
    raise SystemExit(0)
dec = pd.read_csv(OUT / "decade_regional.csv")
order = ["1950s", "1960s", "1970s", "1980s", "1990s", "2000s", "2010-14"]
labels = ["1950s", "1960s", "1970s", "1980s", "1990s", "2000s", "2010–\n2014"]
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), constrained_layout=True)
for ax, col, ylabel, ymax, tag in ((axes[0], "TFS", "Telecoupled flow share (TFS)", 0.7, "a"),
                                    (axes[1], "ENP_T", "Equivalent number of distant\nfishing nations (ENP$_T$)", 8, "b")):
    for region, color, name in (("Africa (West)", BLUE, "West Africa"), ("Oceania", ORANGE, "Oceania")):
        s = dec[dec["region"] == region].set_index("decade").loc[order, col]
        ax.plot(range(len(order)), s.values, color=color, lw=2, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1, zorder=3)
        ax.annotate(name, (len(order) - 1, s.values[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", ha="left", color=INK, fontsize=8.5)
    ax.set_xticks(range(len(order)), labels, fontsize=7)
    ax.set_xlim(-0.4, len(order) - 1 + 1.5)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.text(-0.18, 1.04, tag, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
fig.savefig(FIG / "fig_s2_decades.png", dpi=300)
print("Wrote figures/fig_s2_decades.png")
plt.close(fig)

