"""
figures and tests.

Input : 5_Results/3_Merged/model_data.csv
Output: 5_Results/4_Figures_and_Tests/
          fig_spad_sdr_by_class.png   SPAD and SDR by heat-tolerance class and flight
          fig_reflectance.png         mean reflectance per band, by class and flight
          fig_correlations.png        correlation of every feature with SPAD, SDR and heat set index
          tests.csv                   Kruskal-Wallis and pairwise Mann-Whitney (Holm) per flight
Run in VS Code.
"""



# ==========================================================================
# IMPORTS
# Load the plotting, table and statistics libraries.
# ==========================================================================
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from scipy import stats



# ==========================================================================
# SETTINGS
# Set the file paths, labels, colors, fonts and figure sizes.
# ==========================================================================
BASE = "R:/Md_Jahid_Hasan_Jone/1_Experiments_Data/5_Phenotyping/Drone_MS_Phenotyping/"
IN_FILE = BASE + "5_Results/3_Merged/model_data.csv"
OUT_DIR = BASE + "5_Results/4_Figures_and_Tests/"

STAT = "mean"
BASELINE = "F1"
CLASSES = ["sensitive", "moderate", "tolerant"]
BANDS = ["B", "G", "R", "RE", "NIR"]
DPI = 600
FLIGHT_LABELS = {"F1": "F1", "F2": "F2", "F3": "F3", "F4": "F4"}   # change to days, e.g. "F1": "5 DAA"
SDR_AS_DECLINE = True     # plot -SDR, so a larger value means more SPAD lost (the tables keep SDR as is)

# colors (same palette as 5_Classification.py)
COLORS = {"sensitive": "#E8833A", "moderate": "#3C78B4", "tolerant": "#3E9E62"}    # lines and outlines
FILLS = {"sensitive": "#F7C29A", "moderate": "#98BBE3", "tolerant": "#94CDA4"}     # violin fill
CLASS_LABELS = {"sensitive": "Heat sensitive type", "moderate": "Moderately heat tolerant type",
                "tolerant": "Heat tolerant type"}
PANEL_BG = "#EBEBE8"
DIVERGING = LinearSegmentedColormap.from_list("blue_white_orange", [COLORS["moderate"], "#FFFFFF", COLORS["sensitive"]])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"]})

# sizes shared by the three figures (all are 12 inches wide, so text prints at the same size)
FIG_W = 12
TICK_SIZE, STRIP_SIZE, AXIS_SIZE, LEGEND_SIZE, LETTER_SIZE = 10, 11, 13, 12, 16
plt.rcParams.update({"font.size": TICK_SIZE, "xtick.labelsize": TICK_SIZE, "ytick.labelsize": TICK_SIZE})



# ==========================================================================
# LOAD DATA
# Read the merged table and list the flights and features.
# ==========================================================================
os.makedirs(OUT_DIR, exist_ok=True)
df = pd.read_csv(IN_FILE, dtype={"plot_no": str})
df = df.dropna(subset=["class"])
df["class"] = pd.Categorical(df["class"], CLASSES, ordered=True)
flights = sorted(df.Flight.unique())
later = [f for f in flights if f != BASELINE]
features = [c[: -len(STAT) - 1] for c in df.columns if c.endswith(f"_{STAT}")] # Recover feature names by cutting the '_mean' ending from column names.



# ==========================================================================
# STATISTICAL TESTS
# Compare SPAD and SDR between classes within each flight.
# ==========================================================================
def holm(p):
    p = np.asarray(p)
    # Holm correction: go from the smallest p-value up and never let the adjusted value fall.
    order, m = np.argsort(p), len(p)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj

rows, pair_p = [], {}
for trait in ["SPAD", "SDR"]:
    for fl in (flights if trait == "SPAD" else later):
        sub = df[df.Flight == fl].dropna(subset=[trait])
        groups = {c: sub.loc[sub["class"] == c, trait].to_numpy() for c in CLASSES}
        # Skip the test if a class has too few plots.
        if any(len(v) < 2 for v in groups.values()):
            print(f"{trait} {fl}: a class has fewer than 2 plots, no test")
            continue
        pairs = list(itertools.combinations(CLASSES, 2))
        # Test all three class pairs and correct the p-values together.
        p_adj = holm([stats.mannwhitneyu(groups[a], groups[b]).pvalue for a, b in pairs])
        pair_p[(trait, fl)] = dict(zip(pairs, p_adj))
        row = {"trait": trait, "Flight": fl, "kruskal_p": stats.kruskal(*groups.values()).pvalue}
        # Add one column of corrected p-values for each class pair.
        row.update({f"{a}_vs_{b}_holm_p": pa for (a, b), pa in zip(pairs, p_adj)})
        rows.append(row)
pd.DataFrame(rows).to_csv(OUT_DIR + "tests.csv", index=False)



# ==========================================================================
# PLOT HELPERS
# Draw significance labels, label boxes, the legend and violin panels.
# ==========================================================================
def sig(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else "ns"

def strip(ax, x, width, label, height):
    """Bordered white box with a bold label under a panel; height is a fraction of the panel height."""
    trans = ax.get_xaxis_transform()
    ax.add_patch(Rectangle((x, -height), width, height, transform=trans, facecolor="white", edgecolor="black",
                           lw=0.9, clip_on=False))
    ax.text(x + width / 2, -height * 43 / 85, label, transform=trans, color="black", ha="center", va="center",
            fontweight="bold", fontsize=STRIP_SIZE)

def class_legend(fig, **kwargs):
    handles = [Patch(facecolor=FILLS[c], edgecolor=COLORS[c], label=CLASS_LABELS[c]) for c in CLASSES]
    fig.legend(handles=handles, loc="lower center", ncol=len(CLASSES), frameon=False,
               prop={"weight": "bold", "size": LEGEND_SIZE}, handlelength=3, handleheight=1.4,
               columnspacing=4, **kwargs)

def violin_panel(ax, trait, flight_list, ylabel, letter, sign=1):
    offsets, width = [-0.27, 0.0, 0.27], 0.25
    everything = sign * df.loc[df.Flight.isin(flight_list), trait].dropna()
    lo, top = everything.min(), everything.max()
    pad = 0.05 * (top - lo or 1)
    lo -= pad
    hi = lo + (top - lo) / 0.76          # the upper part of the panel is left for the brackets
    ax.set_ylim(lo, hi)
    ax.set_xlim(-0.5, len(flight_list) - 0.5)
    ax.set_facecolor(PANEL_BG)
    # Needed to place brackets at a fixed height in the panel.
    trans = ax.get_xaxis_transform()     # x in data units, y as a fraction of the panel height

    for i, fl in enumerate(flight_list):
        for off, c in zip(offsets, CLASSES):
            v = sign * df.loc[(df.Flight == fl) & (df["class"] == c), trait].dropna().to_numpy()
            if len(v) == 0:
                continue
            x = i + off
            if len(v) > 1:
                body = ax.violinplot(v, positions=[x], widths=width, showextrema=False)["bodies"][0]
                body.set_facecolor(FILLS[c])
                body.set_edgecolor(COLORS[c])
                body.set_linewidth(1.1)
                body.set_alpha(1)
            # Draw a box plot inside the violin: whiskers to 1.5 x IQR, thick bar for the IQR, dot for median.
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            reach = 1.5 * (q3 - q1)
            ax.vlines(x, v[v >= q1 - reach].min(), v[v <= q3 + reach].max(), color=COLORS[c], lw=1, zorder=3)
            ax.vlines(x, q1, q3, color=COLORS[c], lw=4.5, zorder=4)
            ax.plot(x, med, "o", ms=3, color="white", zorder=5)

        # brackets: dashed for neighbouring classes, solid for sensitive vs tolerant
        # Draw one bracket per class pair.
        for (a, b), p in pair_p.get((trait, fl), {}).items():
            ia, ib = CLASSES.index(a), CLASSES.index(b)
            wide = ib - ia == 2
            x1, x2 = i + offsets[ia], i + offsets[ib]
            if not wide:                  # small gap between the two dashed brackets
                x1, x2 = x1 + 0.025, x2 - 0.025
            y = 0.895 if wide else 0.815
            ax.plot([x1, x1, x2, x2], [y - 0.022, y, y, y - 0.022], transform=trans, color="black",
                    lw=0.9, ls="-" if wide else (0, (2, 2)))
            label = sig(p)
            ax.text((x1 + x2) / 2, y + (0.008 if label == "ns" else -0.008), label, transform=trans,
                    ha="center", va="bottom", fontsize=11 if label == "ns" else 13)

        strip(ax, i - 0.5, 1, FLIGHT_LABELS.get(fl, fl), 0.085)
        if i:
            ax.axvline(i - 0.5, color="black", lw=0.9)

    # Put y ticks only over the data range, not in the bracket area.
    ticks = MaxNLocator(7, steps=[1, 2, 5, 10]).tick_values(lo, top)
    ax.set_yticks([t for t in ticks if lo <= t <= top + pad])
    ax.set_xticks([])
    ax.set_ylabel(ylabel, fontsize=AXIS_SIZE, fontweight="bold")
    ax.text(0.008, 0.985, letter, transform=ax.transAxes, va="top", fontsize=LETTER_SIZE, fontweight="bold")



# ==========================================================================
# FIGURE: SPAD AND SDR
# Plot SPAD and SPAD decline by class and flight.
# ==========================================================================
fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 4.8),
                         gridspec_kw={"width_ratios": [len(flights), max(len(later), 1)]})
violin_panel(axes[0], "SPAD", flights, "SPAD", "A")
violin_panel(axes[1], "SDR", later, "SPAD decline rate (%)" if SDR_AS_DECLINE else "SPAD change (%)", "B",
             sign=-1 if SDR_AS_DECLINE else 1)
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=3)
class_legend(fig)
fig.savefig(OUT_DIR + "fig_spad_sdr_by_class.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)



# ==========================================================================
# FIGURE: REFLECTANCE
# Plot mean reflectance (+/- SD) of each band by class and flight.
# ==========================================================================
fig, ax = plt.subplots(figsize=(FIG_W, 4.8))
ax.set_facecolor(PANEL_BG)
n = len(BANDS)                      # each flight takes n x positions
ticks = []
for i, fl in enumerate(flights):
    sub = df[df.Flight == fl]
    # Give each flight its own block of x positions, one per band.
    x = i * n + np.arange(n)
    ticks.extend(x)
    for k, c in enumerate(CLASSES):
        v = sub.loc[sub["class"] == c, [f"{b}_{STAT}" for b in BANDS]]
        ax.errorbar(x + (k - 1) * 0.16,   # small side shift so the classes do not hide each other
                    v.mean(), yerr=v.std(), color=COLORS[c], lw=1.5, capsize=3, marker="o", ms=6,
                    mfc=FILLS[c], mec=COLORS[c], mew=1.2)
    if i:
        ax.axvline(i * n - 0.5, color="black", lw=0.9)
ax.set_xlim(-0.5, len(flights) * n - 0.5)
lo, hi = ax.get_ylim()
ax.set_ylim(lo, hi + 0.14 * (hi - lo))     # room for the panel letters
ax.set_yticks([t for t in ax.get_yticks() if lo <= t <= hi])
ax.set_xticks(ticks, BANDS * len(flights))
ax.tick_params(axis="x", length=0, pad=4)
ax.set_ylabel("Reflectance", fontsize=AXIS_SIZE, fontweight="bold")
for i, fl in enumerate(flights):
    ax.text(i * n - 0.35, 0.975, chr(ord("A") + i), transform=ax.get_xaxis_transform(), va="top",
            fontsize=LETTER_SIZE, fontweight="bold")
    # flight strip below the band names
    trans = ax.get_xaxis_transform()
    ax.add_patch(Rectangle((i * n - 0.5, -0.17), n, 0.085, transform=trans, facecolor="white",
                           edgecolor="black", lw=0.9, clip_on=False))
    ax.text(i * n + (n - 1) / 2, -0.1275, FLIGHT_LABELS.get(fl, fl), transform=trans, color="black",
            ha="center", va="center", fontweight="bold", fontsize=STRIP_SIZE)
fig.tight_layout(rect=(0, 0.08, 1, 1))
class_legend(fig)
fig.savefig(OUT_DIR + "fig_reflectance.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)



# ==========================================================================
# FIGURE: CORRELATIONS
# Show how each feature relates to SPAD, SDR and the heat set index.
# ==========================================================================
def stars(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""     # same levels as the violin plots

def corr_table(cols, y, flight_list):
    """Pearson r for the colors, and 'r + stars' text for the cells."""
    # One table holds r for the cell colors, the other the printed text.
    r_tbl = pd.DataFrame(index=cols, columns=flight_list, dtype=float)
    text = pd.DataFrame("", index=cols, columns=flight_list)
    for fl in flight_list:
        sub = df[df.Flight == fl]
        for c in cols:
            pair = sub[[c, y]].dropna()
            # Correlation needs at least 3 plots and values that vary.
            if len(pair) < 3 or pair[c].nunique() < 2 or pair[y].nunique() < 2:
                continue
            r, p = stats.pearsonr(pair[c], pair[y])
            r_tbl.loc[c, fl] = r
            text.loc[c, fl] = f"{r:.2f}{stars(p)}"
    return r_tbl, text

# Build the three heat map tables.
panels = [("Feature vs SPAD", corr_table([f"{f}_{STAT}" for f in features], "SPAD", flights)),
          ("SIVR vs SDR",
           corr_table([f"{f}_{STAT}_SIVR" for f in features], "SDR", later)),
          ("Feature vs heat set index", corr_table([f"{f}_{STAT}" for f in features], "heat_set_index", flights))]
height = max(6, 0.34 * len(features) + 1.6)
fig = plt.figure(figsize=(FIG_W, height))
# Three heat maps side by side, plus a narrow column for the color bar.
grid = fig.add_gridspec(1, 4, width_ratios=[len(flights), len(later), len(flights), 0.22],
                        left=0.08, right=0.93, top=1 - 0.45 / height, bottom=1.0 / height, wspace=0.42)
cax = fig.add_subplot(grid[3])
panel_h = height - 1.45        # inches
for p, (title, (tbl, text)) in enumerate(panels):
    ax = fig.add_subplot(grid[p])
    ax.set_facecolor(PANEL_BG)
    # Keep only the feature name for the row labels.
    names = [i.split("_")[0] for i in tbl.index]
    # Draw the color bar once, with the first panel.
    sns.heatmap(tbl, vmin=-1, vmax=1, cmap=DIVERGING, ax=ax, cbar=p == 0, cbar_ax=cax if p == 0 else None,
                annot=text.to_numpy(), fmt="", annot_kws={"size": 9}, yticklabels=names, xticklabels=False)
    ax.tick_params(axis="y", rotation=0, length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    for i, fl in enumerate(tbl.columns):
        strip(ax, i, 1, FLIGHT_LABELS.get(fl, fl), 0.35 / panel_h)
        if i:
            ax.axvline(i, color="black", lw=0.9)
    for side in ax.spines.values():
        side.set_visible(True)
    ax.text(0.5, 1 + 0.1 / panel_h, f"{'ABC'[p]}. {title}", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=AXIS_SIZE, fontweight="bold")
cax.set_title("r", fontsize=AXIS_SIZE, fontweight="bold")
fig.text(0.5, 0.25 / height, "Pearson correlation;  * p < 0.05,  ** p < 0.01", ha="center",
         fontsize=LEGEND_SIZE, fontweight="bold")
fig.savefig(OUT_DIR + "fig_correlations.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)
print("Written to", OUT_DIR)
