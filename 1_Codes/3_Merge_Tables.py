"""
merge the three tables into one modeling table.

Inputs : 5_Results/1_Zonal_Stats/index_zonalstat.csv   (plot_no, Flight, index_stat columns)
         5_Results/2_SPAD_Decay/spad_decay.csv         (plot_no, Flight, n_plants, SPAD, SDR)
         2_Input/heatsetindex.csv                      (Plot, Heat_Set_Index; 0 to 1)
         2_Input/plot_meta.csv                         (Plot_ID, Genotype)
Output : 5_Results/3_Merged/model_data.csv

What it adds:
  * <feature>_<stat>_SIVR : percent change of every feature statistic from the baseline flight
    (equation 2 of Li et al. 2025), for example NDVI_mean_SIVR
  * class          : sensitive (0 to 0.4) / moderate (above 0.4 to 0.7) / tolerant (above 0.7) heat set index
"""



# ==========================================================================
# IMPORTS
# Load the libraries.
# ==========================================================================
import os
import re

import numpy as np
import pandas as pd



# ==========================================================================
# SETTINGS
# Set the file paths, column names and the minimum plant pixel count.
# ==========================================================================
BASE        = "R:/Md_Jahid_Hasan_Jone/1_Experiments_Data/5_Phenotyping/Drone_MS_Phenotyping/"
IDX_FILE    = BASE + "5_Results/1_Zonal_Stats/index_zonalstat.csv"
SPAD_FILE   = BASE + "5_Results/2_SPAD_Decay/spad_decay.csv"
HEAT_FILE   = BASE + "2_Input/heatsetindex.csv"
META_FILE   = BASE + "2_Input/plot_meta.csv"
OUT_FILE    = BASE + "5_Results/3_Merged/model_data.csv"

HEAT_ID, HEAT_COL = "Plot", "Heat_Set_Index"
META_ID, META_COL = "Plot_ID", "Genotype"
STATS = ("sum", "mean", "median", "std", "variance", "min", "max", "range")   # as in index_zonalstat.csv
BASELINE = "F1"
MIN_PX = 50              # drop plot x flight rows with fewer plant pixels than this



# ==========================================================================
# PLOT NUMBER
# Turn a plot ID into a three-digit number.
# ==========================================================================
def plot_no(x):
    """'26HS001a' -> '001'."""
    # Take the digits at the end of the ID, ignoring a trailing a or b.
    m = re.search(r"(\d+)\s*[abAB]?\s*$", str(x))
    if not m:
        raise ValueError(f"Cannot read a plot number from '{x}'")
    return m.group(1).zfill(3)



# ==========================================================================
# MERGE TABLES
# Join the index statistics, SPAD, heat set index and genotype.
# ==========================================================================
idx = pd.read_csv(IDX_FILE, dtype={"plot_no": str})
spad = pd.read_csv(SPAD_FILE, dtype={"plot_no": str})
heat = pd.read_csv(HEAT_FILE)
heat["plot_no"] = heat[HEAT_ID].map(plot_no)
# Average the heat set index if a plot has more than one row.
heat = heat.groupby("plot_no", as_index=False)[HEAT_COL].mean().rename(columns={HEAT_COL: "heat_set_index"})

df = idx[idx.px_count >= MIN_PX].copy()
print(f"{len(idx) - len(df)} plot x flight rows dropped (fewer than {MIN_PX} plant pixels)")
# Left joins keep every image row even when SPAD or the heat set index is missing.
df = df.merge(spad, on=["plot_no", "Flight"], how="left").merge(heat, on="plot_no", how="left")

if os.path.exists(META_FILE):
    meta = pd.read_csv(META_FILE)
    meta["plot_no"] = meta[META_ID].map(plot_no)
    meta = meta.drop_duplicates("plot_no")[["plot_no", META_COL]].rename(columns={META_COL: "Genotype"})
    df = df.merge(meta, on="plot_no", how="left")
else:
    print("No plot_meta.csv found: every plot is treated as its own genotype in the train/test split")
    df["Genotype"] = df["plot_no"]
df["Genotype"] = df["Genotype"].fillna(df["plot_no"])



# ==========================================================================
# CHANGE FROM BASELINE (SIVR)
# Calculate the percent change of every feature statistic from the first flight.
# ==========================================================================
assert not df.duplicated(["plot_no", "Flight"]).any(), "Duplicated plot x flight rows"
# Feature columns are the ones ending in a statistic name; pixel counts are left out.
feat_cols = [c for c in df.columns if c.rsplit("_", 1)[-1] in STATS and c not in ("plot_px", "px_count")]
base = df[df.Flight == BASELINE].set_index("plot_no")[feat_cols]
# Line up each row with the baseline values of the same plot.
x0 = base.reindex(df["plot_no"]).to_numpy()
sivr = (df[feat_cols].to_numpy() - x0) / x0 * 100
# A zero or missing baseline gives no usable percent change.
sivr[~np.isfinite(sivr)] = np.nan
sivr_cols = [c + "_SIVR" for c in feat_cols]
df = pd.concat([df, pd.DataFrame(sivr, columns=sivr_cols, index=df.index)], axis=1)



# ==========================================================================
# HEAT TOLERANCE CLASSES
# Assign sensitive (0-0.4), moderate (>0.4-0.7) or tolerant (>0.7) from the heat set index.
# ==========================================================================
# One heat set index per genotype; rounding stops float noise moving a value across a cutoff.
geno = df.drop_duplicates("plot_no").groupby("Genotype")["heat_set_index"].mean().dropna().round(6)
# The upper limit of each bin is included, so 0.4 is sensitive and 0.7 is moderate.
cls = pd.cut(geno, [-np.inf, 0.4, 0.7, np.inf], labels=["sensitive", "moderate", "tolerant"])
df["class"] = df["Genotype"].map(cls).astype(object)
print(df.drop_duplicates("plot_no")["class"].value_counts(dropna=False).to_string())



# ==========================================================================
# SAVE
# Write the merged modeling table.
# ==========================================================================
os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
df.to_csv(OUT_FILE, index=False)
print(f"Written: {OUT_FILE}  ({len(df)} rows, {len(feat_cols)} feature statistics)")
