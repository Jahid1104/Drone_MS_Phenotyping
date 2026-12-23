"""
Step 6: choose the zonal statistics, then classify plots into heat-tolerance classes
(sensitive / medium / tolerant).

Part 1 - choose the statistics. For every split, the script compares sets of zonal statistics
(mean only, mean + std, all, ...) on the TRAINING genotypes only, with a random forest and a logistic
regression (fixed settings, 5-fold cross-validation split by genotype, repeated SELECT_REPEATS times).
The set with the highest kappa is used if it beats "mean" alone by more than MIN_GAIN; otherwise "mean"
is kept. The test genotypes are never used for this choice.

Part 2 - classify, following Li et al. (2025): decision tree (DT), random forest (RF), support vector
machine (SVM) and logistic regression (LR); grid search with 10-fold cross-validation, recursive feature
elimination (RFE) with 10-fold cross-validation, overall accuracy (OA) and kappa on the held-out test
genotypes (80:20 split, stratified by class). A genotype is never in both sets (by plot if there is no
plot_meta.csv).

FEATS = "SI"   : index values on that flight (the paper's SPAD-trait models)
FEATS = "SIVR" : change of the index values from the baseline flight (the paper's SDR-trait models)
Run the script once with each FEATS setting.

Input : 5_Results/3_Merged/model_data.csv
Output: 5_Results/5_Classification/  stat_selection_<FEATS>.csv, model_results_<FEATS>.csv,
        selected_features_<FEATS>.csv, fig_*.png
Run in VS Code. Needs scikit-learn 1.2 or newer. The full run takes a long time (RF grid and RFE).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, cohen_kappa_score,
                             confusion_matrix)
from sklearn.model_selection import (GridSearchCV, GroupKFold, StratifiedGroupKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------- settings
BASE = "/.../.../Drone_MS_Phenotyping/"
IN_FILE = BASE + "5_Results/3_Merged/model_data.csv"
OUT_DIR = BASE + "5_Results/5_Classification/"
FEATS = "SIVR"            # "SI" or "SIVR"
STATS_USED = None         # None = choose automatically (Part 1); or fix it, for example ["mean", "std"]
STAT_SETS = {             # sets of zonal statistics compared in Part 1
    "mean": ["mean"],
    "median": ["median"],
    "std": ["std"],
    "min": ["min"],
    "max": ["max"],
    "mean+std": ["mean", "std"],
    "mean+median+std": ["mean", "median", "std"],
    "mean+min+max": ["mean", "min", "max"],
    "all": ["sum", "mean", "median", "std", "variance", "min", "max", "range"],
}
MIN_GAIN = 0.02           # a set must beat "mean" by this much kappa to be chosen
SELECT_REPEATS = 3        # cross-validation repeats used to compare the sets
BASELINE = "F1"
SEEDS = [42]              # use list(range(10)) for the numbers you report
FLIGHTS = []              # empty = all flights after the baseline; ["F2"] to test the setup quickly
LABELS = ["sensitive", "medium", "tolerant"]
# -------------------------------------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
df = pd.read_csv(IN_FILE, dtype={"plot_no": str}).replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["class"])
features = [c[:-5] for c in df.columns if c.endswith("_mean")]
flights = FLIGHTS or sorted(f for f in df.Flight.unique() if f != BASELINE)
tag = FEATS


def columns(stats):
    return [f"{f}_{s}" + ("" if FEATS == "SI" else "_SIVR") for s in stats for f in features]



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
    return Pipeline([("scale", StandardScaler()), ("clf", est)])


SELECT_MODELS = {
    "RF": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=1, n_jobs=-1),
    "LR": lambda: LogisticRegression(C=1.0, max_iter=5000),
}


def choose_stats(train, seed):
    """Part 1: compare the sets of statistics on the training genotypes only."""
    rows = []
    for set_name, stats in STAT_SETS.items():
        cols = columns(stats)
        for flight in flights:
            sub = train[train.Flight == flight].dropna(subset=cols)
            X, y, g = sub[cols].to_numpy(), sub["class"].to_numpy(), sub["Genotype"].to_numpy()
            for name, make in SELECT_MODELS.items():
                for rep in range(SELECT_REPEATS):
                    pred = np.empty(len(y), dtype=object)
                    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed * 100 + rep)
                    for tr, te in cv.split(X, y, g):
                        m = Pipeline([("scale", StandardScaler()), ("clf", make())])
                        pred[te] = m.fit(X[tr], y[tr]).predict(X[te])
                    rows.append(dict(stat_set=set_name, Flight=flight, model=name, rep=rep,
                                     OA=accuracy_score(y, pred) * 100, kappa=cohen_kappa_score(y, pred)))
    res = pd.DataFrame(rows)
    table = res.groupby("stat_set", sort=False)[["OA", "kappa"]].mean()
    best = table["kappa"].idxmax()
    chosen = best if table.loc[best, "kappa"] - table.loc["mean", "kappa"] > MIN_GAIN else "mean"
    table = table.reset_index()
    table.insert(0, "seed", seed)
    table["chosen"] = table["stat_set"] == chosen
    return chosen, table


def select_features(name, X, y, g):
    """RFE with 10-fold CV. The SVM uses a linear kernel here only because RFE needs feature weights."""
    est = {"DT": DecisionTreeClassifier(random_state=1),
           "RF": RandomForestClassifier(n_estimators=300, random_state=1, n_jobs=-1),
           "SVM": SVC(kernel="linear", C=1),
           "LR": LogisticRegression(max_iter=5000)}[name]
    rfe = RFECV(est, step=1, cv=GroupKFold(n_splits=10), scoring="accuracy", min_features_to_select=2)
    rfe.fit(StandardScaler().fit_transform(X), y, groups=g)
    return rfe.support_, rfe.cv_results_["mean_test_score"]


geno = df.drop_duplicates("Genotype")[["Genotype", "class"]]
rows, cms, curves, chosen, selection = [], {}, {}, [], []
for seed in SEEDS:
    g_tr, g_te = train_test_split(geno["Genotype"], test_size=0.2, stratify=geno["class"], random_state=seed)
    train, test = df[df.Genotype.isin(g_tr)], df[df.Genotype.isin(g_te)]

    # Part 1: which zonal statistics
    if STATS_USED is None:
        set_name, table = choose_stats(train, seed)
        selection.append(table)
        print(f"seed {seed}: statistics chosen = {set_name}")
        print(table.round(3).to_string(index=False))
        stats = STAT_SETS[set_name]
    else:
        set_name, stats = "fixed", STATS_USED
    cols = columns(stats)

    # Part 2: classification
    for flight in flights:
        tr_df = train[train.Flight == flight].dropna(subset=cols)
        te_df = test[test.Flight == flight].dropna(subset=cols)
        Xtr, ytr, gtr = tr_df[cols].to_numpy(), tr_df["class"].to_numpy(), tr_df["Genotype"].to_numpy()
        Xte, yte = te_df[cols].to_numpy(), te_df["class"].to_numpy()
        for name, (est, grid) in make_models().items():
            for fs in ["all", "RFE"]:
                if fs == "RFE":
                    keep, curve = select_features(name, Xtr, ytr, gtr)
                    curves[(flight, name)] = curve
                    chosen.append(dict(Flight=flight, seed=seed, model=name, stat_set=set_name,
                                       selected=", ".join(np.array(cols)[keep])))
                else:
                    keep = np.ones(len(cols), dtype=bool)
                gs = GridSearchCV(pipe(est), grid, cv=GroupKFold(n_splits=10),
                                  scoring="accuracy", n_jobs=-1)
                gs.fit(Xtr[:, keep], ytr, groups=gtr)
                pred = gs.predict(Xte[:, keep])
                rows.append(dict(Flight=flight, seed=seed, model=name, features=fs, stat_set=set_name,
                                 n_features=int(keep.sum()),
                                 OA=accuracy_score(yte, pred) * 100,
                                 kappa=cohen_kappa_score(yte, pred)))
                cms[(flight, seed, name, fs)] = confusion_matrix(yte, pred, labels=LABELS)

if selection:
    pd.concat(selection).to_csv(f"{OUT_DIR}stat_selection_{tag}.csv", index=False)
res = pd.DataFrame(rows)
res.to_csv(f"{OUT_DIR}model_results_{tag}.csv", index=False)
pd.DataFrame(chosen).to_csv(f"{OUT_DIR}selected_features_{tag}.csv", index=False)
summary = res.groupby(["Flight", "model", "features"], as_index=False)[["OA", "kappa"]].mean()
print(summary.round(2).to_string(index=False))

# OA and kappa by flight (Fig. 9)
for metric in ["OA", "kappa"]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, fs in zip(axes, ["all", "RFE"]):
        summary[summary.features == fs].pivot(index="Flight", columns="model", values=metric) \
            .plot(marker="o", ax=ax, title=f"{metric}, {fs} features")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}fig_{metric}_{tag}.png", dpi=300)
    plt.close()

# RFE curves (Fig. 7)
fig, axes = plt.subplots(1, len(flights), figsize=(4 * len(flights), 3.5), sharey=True)
axes = np.atleast_1d(axes)
for ax, flight in zip(axes, flights):
    for name in ["DT", "RF", "SVM", "LR"]:
        c = curves[(flight, name)]
        ax.plot(range(2, 2 + len(c)), c, label=name)
    ax.set_title(flight)
    ax.set_xlabel("Number of features")
axes[0].set_ylabel("Cross-validation accuracy")
axes[0].legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}fig_RFE_{tag}.png", dpi=300)
plt.close()

# confusion matrices of the best RFE model (Fig. 8)
best = summary[summary.features == "RFE"].sort_values("kappa", ascending=False).iloc[0]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
for ax, name in zip(axes, ["DT", "RF", "SVM", "LR"]):
    cm = sum(cms[(best["Flight"], s, name, "RFE")] for s in SEEDS)
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, colorbar=False)
    ax.set_title(f"{name}, {best['Flight']}")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}fig_confusion_{tag}.png", dpi=300)
print("Written to", OUT_DIR)
