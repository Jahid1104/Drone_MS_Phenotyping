"""
Step 6: classify plots into heat-tolerance classes (sensitive / medium / tolerant).

Follows Li et al. (2025): decision tree (DT), random forest (RF), support vector machine (SVM)
and logistic regression (LR); 80:20 train/test split, grid search with 10-fold cross-validation,
recursive feature elimination (RFE) with 10-fold cross-validation, overall accuracy (OA) and kappa.
The split is by genotype (by plot if there is no plot_meta.csv), so a genotype is never in both sets.

FEATS = "SI"   : index values on that flight (the paper's SPAD-trait models)
FEATS = "SIVR" : change of the index values from the baseline flight (the paper's SDR-trait models)
Run the script once with each setting.

Input : 5_Results/3_Merged/model_data.csv
Output: 5_Results/5_Classification/  model_results_*.csv, selected_features_*.csv, fig_*.png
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
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------- settings
BASE = "/.../.../Drone_MS_Phenotyping/"
IN_FILE = BASE + "5_Results/3_Merged/model_data.csv"
OUT_DIR = BASE + "5_Results/5_Classification/"
FEATS = "SIVR"            # "SI" or "SIVR"
BASELINE = "F1"
SEEDS = [42]              # use list(range(10)) for the numbers you report
FLIGHTS = []                # empty = all flights after the baseline; ["F2"] to test the setup quickly
LABELS = ["sensitive", "medium", "tolerant"]
# -------------------------------------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
df = pd.read_csv(IN_FILE, dtype={"plot_no": str}).replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["class"])
suffix = "_mean" if FEATS == "SI" else "_SIVR"
cols = [c for c in df.columns if c.endswith(suffix)]
flights = FLIGHTS or sorted(f for f in df.Flight.unique() if f != BASELINE)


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


def select_features(name, X, y, g):
    """RFE with 10-fold CV. The SVM uses a linear kernel here only because RFE needs feature weights."""
    est = {"DT": DecisionTreeClassifier(random_state=1),
           "RF": RandomForestClassifier(n_estimators=300, random_state=1, n_jobs=-1),
           "SVM": SVC(kernel="linear", C=1),
           "LR": LogisticRegression(max_iter=5000)}[name]
    rfe = RFECV(est, step=1, cv=GroupKFold(n_splits=10), scoring="accuracy", min_features_to_select=2)
    rfe.fit(StandardScaler().fit_transform(X), y, groups=g)
    return rfe.support_, rfe.cv_results_["mean_test_score"]


rows, cms, curves, chosen = [], {}, {}, []
for flight in flights:
    sub = df[df.Flight == flight].dropna(subset=cols)
    X, y, g = sub[cols].to_numpy(), sub["class"].to_numpy(), sub["Genotype"].to_numpy()
    for seed in SEEDS:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, y, g))
        for name, (est, grid) in make_models().items():
            for fs in ["all", "RFE"]:
                if fs == "RFE":
                    keep, curve = select_features(name, X[tr], y[tr], g[tr])
                    curves[(flight, name)] = curve
                    chosen.append(dict(Flight=flight, seed=seed, model=name,
                                       selected=", ".join(np.array(cols)[keep])))
                else:
                    keep = np.ones(len(cols), dtype=bool)
                gs = GridSearchCV(pipe(est), grid, cv=GroupKFold(n_splits=10),
                                  scoring="accuracy", n_jobs=-1)
                gs.fit(X[tr][:, keep], y[tr], groups=g[tr])
                pred = gs.predict(X[te][:, keep])
                rows.append(dict(Flight=flight, seed=seed, model=name, features=fs,
                                 n_features=int(keep.sum()),
                                 OA=accuracy_score(y[te], pred) * 100,
                                 kappa=cohen_kappa_score(y[te], pred)))
                cms[(flight, seed, name, fs)] = confusion_matrix(y[te], pred, labels=LABELS)

res = pd.DataFrame(rows)
res.to_csv(f"{OUT_DIR}model_results_{FEATS}.csv", index=False)
pd.DataFrame(chosen).to_csv(f"{OUT_DIR}selected_features_{FEATS}.csv", index=False)
summary = res.groupby(["Flight", "model", "features"], as_index=False)[["OA", "kappa"]].mean()
print(summary.round(2).to_string(index=False))

# OA and kappa by flight (Fig. 9)
for metric in ["OA", "kappa"]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, fs in zip(axes, ["all", "RFE"]):
        summary[summary.features == fs].pivot(index="Flight", columns="model", values=metric) \
            .plot(marker="o", ax=ax, title=f"{metric}, {fs} features")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}fig_{metric}_{FEATS}.png", dpi=300)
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
plt.savefig(f"{OUT_DIR}fig_RFE_{FEATS}.png", dpi=300)
plt.close()

# confusion matrices of the best RFE model (Fig. 8)
best = summary[summary.features == "RFE"].sort_values("kappa", ascending=False).iloc[0]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
for ax, name in zip(axes, ["DT", "RF", "SVM", "LR"]):
    cm = sum(cms[(best["Flight"], s, name, "RFE")] for s in SEEDS)
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, colorbar=False)
    ax.set_title(f"{name}, {best['Flight']}")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}fig_confusion_{FEATS}.png", dpi=300)
print("Written to", OUT_DIR)
