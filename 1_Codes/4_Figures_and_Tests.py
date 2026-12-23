"""
Step 5: figures and tests (Fig. 4, 5 and 6 of Li et al. 2025).

Input : 5_Results/3_Merged/model_data.csv
Output: 5_Results/4_Figures_and_Tests/
          fig_spad_sdr_by_class.png   SPAD and SDR by heat-tolerance class and flight (Fig. 4)
          fig_reflectance.png         mean reflectance per band, by class and flight (Fig. 5)
          fig_correlations.png        correlation of every feature with SPAD, SDR and heat set index (Fig. 6)
          tests.csv                   Kruskal-Wallis and pairwise Mann-Whitney (Holm) per flight
Run in VS Code.
"""
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# ---------------------------------------------------------------- settings
BASE = "/.../.../Drone_MS_Phenotyping/"
IN_FILE = BASE + "5_Results/3_Merged/model_data.csv"
OUT_DIR = BASE + "5_Results/4_Figures_and_Tests/"
STAT = "mean"
BASELINE = "F1"
CLASSES = ["sensitive", "medium", "tolerant"]
BANDS = ["B", "G", "R", "RE", "NIR"]
# -------------------------------------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
df = pd.read_csv(IN_FILE, dtype={"plot_no": str})
df = df.dropna(subset=["class"])
df["class"] = pd.Categorical(df["class"], CLASSES, ordered=True)
flights = sorted(df.Flight.unique())
later = [f for f in flights if f != BASELINE]
features = [c[: -len(STAT) - 1] for c in df.columns if c.endswith(f"_{STAT}")]


def holm(p):
    p = np.asarray(p)
    order, m = np.argsort(p), len(p)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


# ---- Fig. 4: SPAD and SDR by class and flight
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.violinplot(data=df, x="Flight", y="SPAD", hue="class", order=flights, hue_order=CLASSES,
               cut=0, inner="quartile", ax=axes[0])
sns.violinplot(data=df[df.Flight.isin(later)], x="Flight", y="SDR", hue="class", order=later,
               hue_order=CLASSES, cut=0, inner="quartile", ax=axes[1])
axes[1].set_ylabel("SPAD decay rate (%)")
plt.tight_layout()
plt.savefig(OUT_DIR + "fig_spad_sdr_by_class.png", dpi=300)
plt.close()

# ---- tests: Kruskal-Wallis and pairwise Mann-Whitney with Holm correction
rows = []
for trait in ["SPAD", "SDR"]:
    for fl in (flights if trait == "SPAD" else later):
        sub = df[df.Flight == fl].dropna(subset=[trait])
        groups = {c: sub.loc[sub["class"] == c, trait].to_numpy() for c in CLASSES}
        if any(len(v) < 2 for v in groups.values()):
            continue
        pairs = list(itertools.combinations(CLASSES, 2))
        p_adj = holm([stats.mannwhitneyu(groups[a], groups[b]).pvalue for a, b in pairs])
        row = {"trait": trait, "Flight": fl, "kruskal_p": stats.kruskal(*groups.values()).pvalue}
        row.update({f"{a}_vs_{b}_holm_p": pa for (a, b), pa in zip(pairs, p_adj)})
        rows.append(row)
pd.DataFrame(rows).to_csv(OUT_DIR + "tests.csv", index=False)

# ---- Fig. 5: mean reflectance per band, by class and flight
fig, axes = plt.subplots(1, len(flights), figsize=(3.8 * len(flights), 3.5), sharey=True)
for ax, fl in zip(np.atleast_1d(axes), flights):
    sub = df[df.Flight == fl]
    for c in CLASSES:
        s = sub[sub["class"] == c]
        ax.errorbar(BANDS, [s[f"{b}_{STAT}"].mean() for b in BANDS],
                    yerr=[s[f"{b}_{STAT}"].std() for b in BANDS], marker="o", capsize=3, label=c)
    ax.set_title(fl)
np.atleast_1d(axes)[0].set_ylabel("Reflectance")
np.atleast_1d(axes)[0].legend()
plt.tight_layout()
plt.savefig(OUT_DIR + "fig_reflectance.png", dpi=300)
plt.close()


# ---- Fig. 6: correlation of every feature with SPAD, SDR and the heat set index
def corr_table(cols, y, flight_list):
    out = pd.DataFrame(index=cols, columns=flight_list, dtype=float)
    for fl in flight_list:
        sub = df[df.Flight == fl]
        for c in cols:
            out.loc[c, fl] = sub[c].corr(sub[y])
    return out


panels = [("Feature vs SPAD", corr_table([f"{f}_{STAT}" for f in features], "SPAD", flights)),
          ("SIVR vs SDR", corr_table([f"{f}_{STAT}_SIVR" for f in features], "SDR", later)),
          ("Feature vs heat set index", corr_table([f"{f}_{STAT}" for f in features], "heat_set_index", flights))]
fig, axes = plt.subplots(1, 3, figsize=(15, 8))
for ax, (title, tbl) in zip(axes, panels):
    tbl.index = [i.split("_")[0] for i in tbl.index]
    sns.heatmap(tbl, vmin=-1, vmax=1, cmap="RdBu_r", ax=ax, cbar=ax is axes[-1])
    ax.set_title(title)
plt.tight_layout()
plt.savefig(OUT_DIR + "fig_correlations.png", dpi=300)
print("Written to", OUT_DIR)
