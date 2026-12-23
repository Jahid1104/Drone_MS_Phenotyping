"""
Step 3: SPAD decay rate (SDR).

Equation 1 of Li et al. (2025):  SDR_i = (SPAD_i - SPAD_j) / SPAD_j * 100
where i is the flight and j is the baseline (first) flight of the same plot.
A negative SDR is a decline.

If the sheet lists sub-plots (001a, 001b) as separate rows, they are merged into one plot (001):
SPAD is averaged weighted by n_plants, and n_plants is summed. One row per plot needs no merging.

Input : 2_Input/spad.csv  (Plot_ID, Flight, n_plants, SPAD)
Output: 5_Results/2_SPAD_Decay/spad_decay.csv  (plot_no, Flight, n_plants, SPAD, SDR)
Run in VS Code.
"""
import os
import re

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
BASE = "/.../.../Drone_MS_Phenotyping/"
IN_FILE = BASE + "2_Input/spad.csv"
OUT_FILE = BASE + "5_Results/2_SPAD_Decay/spad_decay.csv"
ID_COL, FLIGHT_COL, PLANTS_COL, SPAD_COL = "Plot_ID", "Flight", "n_plants", "SPAD"
BASELINE = "F1"
# -------------------------------------------------------------------------


def plot_no(x):
    """'26HS001a' -> '001'."""
    m = re.search(r"(\d+)\s*[abAB]?\s*$", str(x))
    if not m:
        raise ValueError(f"Cannot read a plot number from '{x}'")
    return m.group(1).zfill(3)


df = pd.read_csv(IN_FILE)
df = df.dropna(subset=[SPAD_COL])
df["plot_no"] = df[ID_COL].map(plot_no)
df["Flight"] = df[FLIGHT_COL].astype(str).str.strip()
df["w"] = df[PLANTS_COL].fillna(0)
df["w_spad"] = df[SPAD_COL] * df["w"]

n_before = len(df)
g = df.groupby(["plot_no", "Flight"]).agg(n_plants=("w", "sum"), w_spad=("w_spad", "sum"),
                                          spad_mean=(SPAD_COL, "mean")).reset_index()
g["SPAD"] = np.where(g["n_plants"] > 0, g["w_spad"] / g["n_plants"].replace(0, np.nan), g["spad_mean"])
spad = g[["plot_no", "Flight", "n_plants", "SPAD"]].copy()
print(f"{n_before} input rows -> {len(spad)} plot x flight rows")

base = spad[spad.Flight == BASELINE].set_index("plot_no")["SPAD"]
spad["SDR"] = (spad["SPAD"] - spad["plot_no"].map(base)) / spad["plot_no"].map(base) * 100
spad["SDR"] = spad["SDR"].replace([np.inf, -np.inf], np.nan)

missing = sorted(set(spad.plot_no) - set(base.index))
if missing:
    print(f"No {BASELINE} SPAD for {len(missing)} plots (SDR is empty): {missing[:10]}")

os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
spad.to_csv(OUT_FILE, index=False)
print("Written:", OUT_FILE)
