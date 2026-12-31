"""
SPAD decay rate (SDR).

Equation: SDR_i = (SPAD_i - SPAD_j) / SPAD_j * 100
where i is the flight and j is the baseline (first) flight of the same plot.
A negative SDR is a decline.

Input : 2_Input/spad.csv  (Plot_ID, Flight, n_plants, SPAD)
Output: 5_Results/2_SPAD_Decay/spad_decay.csv  (plot_no, Flight, n_plants, SPAD, SDR)
SPAD keeps up to 3 decimals; SDR is written with exactly 3.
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
# Set the file paths, column names and baseline flight.
# ==========================================================================
BASE        = "R:/Md_Jahid_Hasan_Jone/1_Experiments_Data/5_Phenotyping/Drone_MS_Phenotyping/"
IN_FILE     = BASE + "2_Input/spad.csv"
OUT_FILE    = BASE + "5_Results/2_SPAD_Decay/spad_decay.csv"

ID_COL      = "Plot_ID"
FLIGHT_COL  = "Flight"
PLANTS_COL  = "n_plants"
SPAD_COL    = "SPAD"
BASELINE    = "F1"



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
# READ AND CLEAN
# Load the SPAD table and prepare the plot, flight and weight columns.
# ==========================================================================
df              = pd.read_csv(IN_FILE)
df[SPAD_COL]    = pd.to_numeric(df[SPAD_COL])  # stops here if a cell is not a number
df              = df.dropna(subset=[SPAD_COL])
df["plot_no"]   = df[ID_COL].map(plot_no)
df["Flight"]    = df[FLIGHT_COL].astype(str).str.strip()
df["w"]         = pd.to_numeric(df[PLANTS_COL]).fillna(0).astype(int)
df["w_spad"]    = df[SPAD_COL] * df["w"]



# ==========================================================================
# ONE VALUE PER PLOT AND FLIGHT
# Combine sub-plot rows, weighting SPAD by plant number.
# ==========================================================================
n_before = len(df)
# Per plot and flight: total plants, sum of SPAD x plants, and the plain mean.
g = df.groupby(["plot_no", "Flight"]).agg(n_plants=("w", "sum"), w_spad=("w_spad", "sum"),
                                          spad_mean=(SPAD_COL, "mean")).reset_index()
# Use the plant-weighted mean, or the plain mean when the plant count is zero.
g["SPAD"] = np.where(g["n_plants"] > 0, g["w_spad"] / g["n_plants"].replace(0, np.nan), g["spad_mean"])
spad = g[["plot_no", "Flight", "n_plants", "SPAD"]].copy()
spad["SPAD"] = spad["SPAD"].round(3)  # removes float noise such as 63.79999999999999
print(f"{n_before} input rows -> {len(spad)} plot x flight rows")



# ==========================================================================
# SPAD DECAY RATE
# Calculate the percent change in SPAD from the baseline flight.
# ==========================================================================
base        = spad[spad.Flight == BASELINE].set_index("plot_no")["SPAD"]
# Give every row the baseline SPAD of its own plot.
base_spad   = spad["plot_no"].map(base)
sdr         = (spad["SPAD"] - base_spad) / base_spad * 100
# Turn division by zero into a missing value and round to 3 decimals.
sdr         = sdr.replace([np.inf, -np.inf], np.nan).round(3) + 0.0  # + 0.0 turns -0.0 into 0.0
# Store as text so 3 decimals are always written.
spad["SDR"] = sdr.map(lambda v: "" if pd.isna(v) else f"{v:.3f}")



# ==========================================================================
# MISSING BASELINE
# Report plots that have no baseline SPAD.
# ==========================================================================
missing = sorted(set(spad.plot_no) - set(base.index))
if missing:
    print(f"No {BASELINE} SPAD for {len(missing)} plots (SDR is empty): {missing[:10]}")



# ==========================================================================
# SAVE
# Write the SPAD and SDR table.
# ==========================================================================
os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
spad.to_csv(OUT_FILE, index=False)
print("Written:", OUT_FILE)
