"""
Classify plots into heat-tolerance classes (sensitive / moderate / tolerant) and reproduce the
classification figures and table of Li et al. (2025): Fig. 7, Fig. 8, Fig. 9 and Table 4.

One run compares two kinds of input, named as in the paper:
  SPAD trait : band and index values on that flight (SI)
  SDR trait  : their percent change from flight 1 (SIVR)
SPAD and SDR themselves are not inputs. The classes come from the heat set index (script 3).
Both traits use the same plots and the same 80:20 split by genotype.

Models: decision tree (DT), random forest (RF), support vector machine (SVM), logistic regression (LR);
grid search with 10-fold cross-validation; recursive feature elimination (RFE) with 10-fold
cross-validation; overall accuracy (OA) and kappa on the held-out test genotypes.

Input : 5_Results/3_Merged/model_data.csv
Output: 5_Results/5_Classification/
        fig7_RFE.png, fig8_confusion.png, fig9_OA_kappa.png, table4_selected_features.csv,
        model_results.csv, confusion_metrics.csv, rfe_scores.csv
        (stat_selection.csv if STATS_USED = None)
Run in VS Code. Needs scikit-learn 1.2 or newer. The full run takes a long time (RF grid and RFE).
"""



# ==========================================================================
# IMPORTS
# Load the plotting, table and scikit-learn libraries.
# ==========================================================================
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import (GridSearchCV, GroupKFold, StratifiedGroupKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier



# ==========================================================================
# SETTINGS
# Set the file paths, flights, statistics, seeds, classes, models and figure style.
# ==========================================================================
BASE = "R:/Md_Jahid_Hasan_Jone/1_Experiments_Data/5_Phenotyping/Drone_MS_Phenotyping/"
IN_FILE = BASE + "5_Results/3_Merged/model_data.csv"
OUT_DIR = BASE + "5_Results/5_Classification/"
FLIGHTS = ["F2", "F3", "F4"]     # the flights after the baseline, as in the paper
FLIGHT_LABELS = {"F2": "F2", "F3": "F3", "F4": "F4"}   # change to days, e.g. "F2": "22 DAA"
STATS_USED = ["mean"]     # as in the paper; None = choose the zonal statistics on the training data
STAT_SETS = {             # sets compared when STATS_USED = None
    "mean": ["mean"], "median": ["median"], "std": ["std"], "min": ["min"], "max": ["max"],
    "mean+std": ["mean", "std"], "mean+median+std": ["mean", "median", "std"],
    "mean+min+max": ["mean", "min", "max"],
    "all": ["sum", "mean", "median", "std", "variance", "min", "max", "range"],
}
MIN_GAIN = 0.02           # a set must beat "mean" by this much kappa to be chosen
SELECT_REPEATS = 3
SEEDS = [42]              # more seeds = more splits; OA and kappa are averaged, matrices are summed
LABELS = ["sensitive", "moderate", "tolerant"]
SHORT = ["S", "M", "T"]   # class names in the confusion matrices
TRAITS = {"SPAD": "", "SDR": "_SIVR"}       # trait name -> column ending
MODELS = ["DT", "RF", "SVM", "LR"]

# figure style (same as 4_Figures_and_Tests.py)
MODEL_COLORS = {"DT": "#E8833A", "RF": "#3C78B4", "SVM": "#3E9E62", "LR": "#8C6BAE"}
OA_COLOR, KAPPA_COLOR = "#E8833A", "#3C78B4"
PANEL_BG = "#EBEBE8"
SEQUENTIAL = LinearSegmentedColormap.from_list("white_blue", ["#FFFFFF", "#98BBE3", "#3C78B4"])
FIG_W, DPI = 12, 600
TICK_SIZE, STRIP_SIZE, AXIS_SIZE, LEGEND_SIZE = 10, 11, 13, 12
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": TICK_SIZE, "xtick.labelsize": TICK_SIZE, "ytick.labelsize": TICK_SIZE})



# ==========================================================================
# LOAD DATA
# Read the merged table and list the features.
# ==========================================================================
os.makedirs(OUT_DIR, exist_ok=True)
df = pd.read_csv(IN_FILE, dtype={"plot_no": str}).replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["class"])
# Cut the 5 characters of '_mean' to get the feature names.
features = [c[:-5] for c in df.columns if c.endswith("_mean")]



# ==========================================================================
# MODEL SETUP
# Define the input columns, the four classifiers and their search grids.
# ==========================================================================
def columns(stats, trait):
    # The SDR trait uses the same names with '_SIVR' added.
    return [f"{f}_{s}{TRAITS[trait]}" for s in stats for f in features]

def make_models():
    return {
        "DT": (DecisionTreeClassifier(random_state=1),
               {"clf__max_depth": [3, 5, 7, None], "clf__min_samples_leaf": [1, 3, 5]}),
        "RF": (RandomForestClassifier(random_state=1, n_jobs=-1),
               {"clf__n_estimators": [200, 500], "clf__max_depth": [None, 5, 10],
                "clf__min_samples_leaf": [1, 3]}),
        "SVM": (SVC(kernel="rbf"),
                {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1]}),
        "LR": (LogisticRegression(max_iter=5000),
               {"clf__C": [0.01, 0.1, 1, 10, 100]}),
    }

def pipe(est):
    # Scaling is refitted inside each training fold, so test folds do not affect it.
    return Pipeline([("scale", StandardScaler()), ("clf", est)])

SELECT_MODELS = {
    "RF": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=1, n_jobs=-1),
    "LR": lambda: LogisticRegression(C=1.0, max_iter=5000),
}



# ==========================================================================
# STATISTIC AND FEATURE SELECTION
# Choose zonal statistics and features using training genotypes only.
# ==========================================================================
def choose_stats(train, seed, trait):
    """Compare the sets of zonal statistics on the training genotypes only."""
    rows = []
    for set_name, stats in STAT_SETS.items():
        cols = columns(stats, trait)
        for flight in FLIGHTS:
            sub = train[train.Flight == flight].dropna(subset=cols)
            X, y, g = sub[cols].to_numpy(), sub["class"].to_numpy(), sub["Genotype"].to_numpy()
            # Score every set with both a random forest and a logistic regression.
            for make in (lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                                        random_state=1, n_jobs=-1),
                         lambda: LogisticRegression(max_iter=5000)):
                for rep in range(SELECT_REPEATS):
                    pred = np.empty(len(y), dtype=object)
                    # Keep each genotype in one fold and the class proportions similar.
                    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed * 100 + rep)
                    for tr, te in cv.split(X, y, g):
                        # Fill in each plot's prediction from the fold where it was held out.
                        pred[te] = pipe(make()).fit(X[tr], y[tr]).predict(X[te])
                    rows.append(dict(stat_set=set_name, kappa=cohen_kappa_score(y, pred)))
    table = pd.DataFrame(rows).groupby("stat_set", sort=False)["kappa"].mean()
    best = table.idxmax()
    # Keep 'mean' unless another set is better by more than MIN_GAIN.
    chosen = best if table[best] - table["mean"] > MIN_GAIN else "mean"
    out = table.reset_index()
    out.insert(0, "seed", seed)
    out.insert(0, "trait", trait)
    out["chosen"] = out["stat_set"] == chosen
    return STAT_SETS[chosen], out

def select_features(name, X, y, g):
    """RFE down to one feature with 10-fold CV. SVM uses a linear kernel because RFE needs weights."""
    est = {"DT": DecisionTreeClassifier(random_state=1),
           "RF": RandomForestClassifier(n_estimators=300, random_state=1, n_jobs=-1),
           "SVM": SVC(kernel="linear", C=1),
           "LR": LogisticRegression(max_iter=5000)}[name]
    # Remove one feature at a time and score each size with 10-fold CV by genotype.
    rfe = RFECV(est, step=1, cv=GroupKFold(n_splits=10), scoring="accuracy", min_features_to_select=1)
    rfe.fit(StandardScaler().fit_transform(X), y, groups=g)
    return rfe.support_, rfe.cv_results_["mean_test_score"]



# ==========================================================================
# TRAIN AND TEST MODELS
# Split by genotype, tune each model and score it on the held-out genotypes.
# ==========================================================================
geno = df.drop_duplicates("Genotype")[["Genotype", "class"]]
rows, cms, curves, picked, selection, scores = [], {}, {}, [], [], []
for seed in SEEDS:
    # Split genotypes 80:20, so no genotype is in both training and test.
    g_tr, g_te = train_test_split(geno["Genotype"], test_size=0.2, stratify=geno["class"], random_state=seed)
    train, test = df[df.Genotype.isin(g_tr)], df[df.Genotype.isin(g_te)]
    stats = {}
    for trait in TRAITS:
        if STATS_USED is None:
            stats[trait], table = choose_stats(train, seed, trait)
            selection.append(table)
        else:
            stats[trait] = STATS_USED
    # Require complete data for both traits so they use the same plots.
    needed = columns(stats["SPAD"], "SPAD") + columns(stats["SDR"], "SDR")   # same plots for both traits
    for trait in TRAITS:
        cols = columns(stats[trait], trait)
        for flight in FLIGHTS:
            print(f"seed {seed}: {trait} trait, {flight}", flush=True)
            tr_df = train[train.Flight == flight].dropna(subset=needed)
            te_df = test[test.Flight == flight].dropna(subset=needed)
            Xtr, ytr, gtr = tr_df[cols].to_numpy(), tr_df["class"].to_numpy(), tr_df["Genotype"].to_numpy()
            Xte, yte = te_df[cols].to_numpy(), te_df["class"].to_numpy()
            for name, (est, grid) in make_models().items():
                for fs in ["all", "RFE"]:
                    if fs == "RFE":
                        # keep marks the selected features; curve is the CV accuracy at each size.
                        keep, curve = select_features(name, Xtr, ytr, gtr)
                        if seed == SEEDS[0]:
                            curves[(trait, flight, name)] = curve
                        # Store one row for every number of features.
                        scores += [dict(trait=trait, Flight=flight, model=name, seed=seed,
                                        n_features=n, cv_accuracy=v) for n, v in enumerate(curve, 1)]
                        # Record the selected feature names without their endings.
                        picked.append(dict(trait=trait, Flight=flight, model=name, seed=seed,
                                           n_features=int(keep.sum()),
                                           features=", ".join(c.replace("_SIVR", "").replace("_mean", "")
                                                              for c in np.array(cols)[keep])))
                    else:
                        # With 'all', every column is kept.
                        keep = np.ones(len(cols), dtype=bool)
                    # Try every parameter combination with 10-fold CV by genotype.
                    gs = GridSearchCV(pipe(est), grid, cv=GroupKFold(n_splits=10), scoring="accuracy", n_jobs=-1)
                    gs.fit(Xtr[:, keep], ytr, groups=gtr)
                    pred = gs.predict(Xte[:, keep])
                    rows.append(dict(trait=trait, Flight=flight, model=name, features=fs, seed=seed,
                                     n_features=int(keep.sum()), OA=accuracy_score(yte, pred) * 100,
                                     kappa=cohen_kappa_score(yte, pred)))
                    # Save the confusion matrix with a fixed class order.
                    cms[(trait, flight, name, fs, seed)] = confusion_matrix(yte, pred, labels=LABELS)



# ==========================================================================
# RESULT TABLES
# Save accuracy, kappa, selected features and RFE scores.
# ==========================================================================
res = pd.DataFrame(rows)
res.to_csv(OUT_DIR + "model_results.csv", index=False)
pd.DataFrame(picked).to_csv(OUT_DIR + "table4_selected_features.csv", index=False)
pd.DataFrame(scores).to_csv(OUT_DIR + "rfe_scores.csv", index=False)
if selection:
    pd.concat(selection).to_csv(OUT_DIR + "stat_selection.csv", index=False)
summary = res.groupby(["trait", "features", "Flight", "model"])[["OA", "kappa"]].mean()



# ==========================================================================
# CONFUSION MATRIX METRICS
# Calculate per-class and average scores from each confusion matrix.
# ==========================================================================
def divide(a, b):
    return a / b if b else np.nan

metric_rows = []
for trait in TRAITS:
    for fs in ["all", "RFE"]:
        for flight in FLIGHTS:
            for name in MODELS:
                # Add the matrices of all seeds.
                cm = sum(cms[(trait, flight, name, fs, s)] for s in SEEDS)
                per_class = []
                for k, label in enumerate(LABELS):
                    # Treat this class as positive and the other two as negative (rows actual, columns predicted).
                    tp = cm[k, k]
                    fn, fp = cm[k].sum() - tp, cm[:, k].sum() - tp
                    tn = cm.sum() - tp - fn - fp
                    recall, spec = divide(tp, tp + fn), divide(tn, tn + fp)
                    # Denominator of the Matthews correlation coefficient.
                    mcc_den = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
                    per_class.append({
                        "class": label, "support": tp + fn, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                        "accuracy": divide(tp + tn, cm.sum()), "precision": divide(tp, tp + fp),
                        "recall": recall, "specificity": spec, "F1": divide(2 * tp, 2 * tp + fp + fn),
                        "NPV": divide(tn, tn + fn), "FPR": divide(fp, fp + tn), "FNR": divide(fn, fn + tp),
                        "balanced_accuracy": (recall + spec) / 2,
                        "MCC": divide(float(tp) * float(tn) - float(fp) * float(fn), mcc_den)})
                total = cm.sum()
                overall = divide(np.trace(cm), total)
                # Agreement expected by chance, used for kappa.
                chance = divide((cm.sum(0) * cm.sum(1)).sum(), total ** 2)
                macro = pd.DataFrame(per_class).drop(columns=["class", "support", "TP", "FP", "FN", "TN"])
                # Average the three classes, then add the overall scores.
                macro = {**macro.mean().to_dict(), "class": "macro_average", "support": total,
                         "overall_accuracy": overall, "kappa": divide(overall - chance, 1 - chance)}
                metric_rows += [{"trait": trait, "features": fs, "Flight": flight, "model": name, **row}
                                for row in per_class + [macro]]
metrics = pd.DataFrame(metric_rows)
counts = ["support", "TP", "FP", "FN", "TN"]
metrics[counts] = metrics[counts].astype("Int64")
metrics.to_csv(OUT_DIR + "confusion_metrics.csv", index=False, float_format="%.4f")



# ==========================================================================
# FIGURE 7: RFE CURVES
# Plot cross-validation accuracy against the number of features.
# ==========================================================================
def save(fig, name):
    fig.savefig(OUT_DIR + name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

fig, axes = plt.subplots(2, len(FLIGHTS), figsize=(FIG_W, 9), squeeze=False)
letters = iter("ABCDEFGHIJ")
for r, trait in enumerate(TRAITS):
    for c, flight in enumerate(FLIGHTS):
        ax = axes[r][c]
        ax.set_facecolor(PANEL_BG)
        for name in MODELS:
            curve = curves[(trait, flight, name)]
            best = int(np.argmax(curve)) + 1
            ax.plot(range(1, len(curve) + 1), curve, color=MODEL_COLORS[name], lw=1.4,
                    label=f"{name} (best: {best})")
            ax.plot(best, curve[best - 1], "o", ms=5, color=MODEL_COLORS[name])
        ax.set_title(f"{next(letters)}. {trait} trait, {FLIGHT_LABELS.get(flight, flight)}",
                     fontsize=AXIS_SIZE, fontweight="bold")
        ax.set_xlabel("Number of features", fontsize=STRIP_SIZE, fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False,
                  prop={"weight": "bold", "size": TICK_SIZE})
    axes[r][0].set_ylabel("Cross-validation accuracy", fontsize=AXIS_SIZE, fontweight="bold")
fig.tight_layout(h_pad=1.5, w_pad=1)
save(fig, "fig7_RFE.png")



# ==========================================================================
# FIGURE 8: CONFUSION MATRICES
# Show actual against predicted classes for every model.
# ==========================================================================
blocks = [("SPAD", "all"), ("SPAD", "RFE"), ("SDR", "all"), ("SDR", "RFE")]
# Sum each model's matrices over seeds; one color scale then serves all panels.
totals = {k: sum(cms[k + (s,)] for s in SEEDS)
          for k in [(t, fl, m, fs) for t, fs in blocks for fl in FLIGHTS for m in MODELS]}
vmax = max(cm.max() for cm in totals.values())
cell_w, cell_h, gap = 1.18, 0.95, 0.08          # inches
block_w = len(MODELS) * (cell_w + gap)
block_h = len(FLIGHTS) * (cell_h + gap)
width, height = 2 * block_w + 2.6, 2 * block_h + 3.8
fig = plt.figure(figsize=(width, height))

def box(x, y, w, h, text, rotation=0):
    """Bordered label box; position and size in inches."""
    fig.add_artist(Rectangle((x / width, y / height), w / width, h / height, transform=fig.transFigure,
                             facecolor="white", edgecolor="black", lw=0.9))
    fig.text((x + w / 2) / width, (y + h / 2) / height, text, ha="center", va="center", rotation=rotation,
             fontweight="bold", fontsize=STRIP_SIZE)

for b, ((trait, fs), letter) in enumerate(zip(blocks, "ABCD")):
    # Place the four blocks in a 2 x 2 layout (positions in inches).
    x0 = 0.75 + (b % 2) * (block_w + 1.0)
    y0 = 1.9 + (1 - b // 2) * (block_h + 1.45)
    for r, flight in enumerate(FLIGHTS):
        y = y0 + (len(FLIGHTS) - 1 - r) * (cell_h + gap)
        for c, name in enumerate(MODELS):
            # add_axes takes fractions of the figure, so divide inches by its size.
            ax = fig.add_axes([(x0 + c * (cell_w + gap)) / width, y / height, cell_w / width, cell_h / height])
            cm = totals[(trait, flight, name, fs)]
            ax.imshow(cm, vmin=0, vmax=vmax, cmap=SEQUENTIAL, aspect="auto")
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=TICK_SIZE,
                            color="white" if cm[i, j] > 0.65 * vmax else "black")
            ax.set_xticks(range(3), SHORT if r == len(FLIGHTS) - 1 else [])
            ax.set_yticks(range(3), SHORT if c == 0 else [])
            ax.tick_params(length=0)
        box(x0 + block_w, y, 0.25, cell_h, FLIGHT_LABELS.get(flight, flight), rotation=270)
    for c, name in enumerate(MODELS):
        box(x0 + c * (cell_w + gap), y0 + block_h, cell_w, 0.27, name)
    fig.text(x0 / width, (y0 + block_h + 0.42) / height,
             f"{letter}. {trait} trait, {'all features' if fs == 'all' else 'RFE features'}",
             fontsize=AXIS_SIZE, fontweight="bold")
    fig.text((x0 - 0.38) / width, (y0 + block_h / 2) / height, "Actual class", rotation=90, va="center",
             ha="center", fontsize=AXIS_SIZE, fontweight="bold")
    fig.text((x0 + block_w / 2) / width, (y0 - 0.45) / height, "Predicted class", ha="center",
             fontsize=AXIS_SIZE, fontweight="bold")
cax = fig.add_axes([0.3, 0.95 / height, 0.4, 0.15 / height])
bar = fig.colorbar(ScalarMappable(Normalize(0, vmax), SEQUENTIAL), cax=cax, orientation="horizontal")
bar.set_label("Number of test plots", fontsize=LEGEND_SIZE, fontweight="bold")
fig.text(0.5, 0.15 / height, "S: heat sensitive;  M: moderately heat tolerant;  T: heat tolerant",
         ha="center", fontsize=LEGEND_SIZE, fontweight="bold")
save(fig, "fig8_confusion.png")



# ==========================================================================
# FIGURE 9: OVERALL ACCURACY AND KAPPA
# Compare OA and kappa across models and flights.
# ==========================================================================
fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 9.5))
low = min(-0.1, np.floor(res["kappa"].min() * 10) / 10 - 0.1)
n = len(MODELS)
for ax, (trait, fs), letter in zip(axes.flat, blocks, "ABCD"):
    ax.set_facecolor(PANEL_BG)
    # Second y axis: OA on the right, kappa on the left, with matching limits.
    right = ax.twinx()
    ax.set_ylim(low, 1.1)
    right.set_ylim(low * 100, 110)
    for i, flight in enumerate(FLIGHTS):
        x = i * n + np.arange(n)
        # Get the scores for this block and flight in the model order.
        values = summary.loc[(trait, fs, flight)].reindex(MODELS)
        for axis, col, color, up, fmt in [(right, "OA", OA_COLOR, 7, "{:.1f}"),
                                          (ax, "kappa", KAPPA_COLOR, -13, "{:.2f}")]:
            axis.plot(x, values[col], color=color, lw=1.5, marker="s", ms=6)
            for xi, v in zip(x, values[col]):
                axis.annotate(fmt.format(v), (xi, v), xytext=(0, up), textcoords="offset points",
                              ha="center", fontsize=8.5, fontweight="bold")
        trans = ax.get_xaxis_transform()
        ax.add_patch(Rectangle((i * n - 0.5, -0.19), n, 0.09, transform=trans, facecolor="white",
                               edgecolor="black", lw=0.9, clip_on=False))
        ax.text(i * n + (n - 1) / 2, -0.145, FLIGHT_LABELS.get(flight, flight), transform=trans,
                ha="center", va="center", fontweight="bold", fontsize=STRIP_SIZE)
        if i:
            ax.axvline(i * n - 0.5, color="black", lw=0.9)
    ax.set_xlim(-0.5, len(FLIGHTS) * n - 0.5)
    ax.set_xticks(range(len(FLIGHTS) * n), MODELS * len(FLIGHTS))
    ax.tick_params(axis="x", length=0, pad=4, labelsize=9)
    ax.set_ylabel("Kappa", fontsize=AXIS_SIZE, fontweight="bold")
    right.set_ylabel("OA (%)", fontsize=AXIS_SIZE, fontweight="bold")
    ax.set_title(f"{letter}. {trait} trait, {'all features' if fs == 'all' else 'RFE features'}",
                 fontsize=AXIS_SIZE, fontweight="bold")
handles = [Line2D([], [], color=c, marker="s", ms=8, lw=1.5, label=l)
           for c, l in [(OA_COLOR, "OA"), (KAPPA_COLOR, "Kappa")]]
fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=3, w_pad=2)
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
           prop={"weight": "bold", "size": LEGEND_SIZE}, handlelength=3, columnspacing=4)
save(fig, "fig9_OA_kappa.png")
print("Written to", OUT_DIR)
