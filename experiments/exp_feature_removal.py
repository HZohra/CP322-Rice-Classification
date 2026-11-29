"""Member 4 - Experiment 1: models with vs. without highly correlated features.

Correlation pruning is decided on the TRAINING split only (no leakage).
Outputs: results/feature_removal_results.csv, results/feature_sets.csv,
         figures/feature_removal_comparison.png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from common import (C_GRID, FEATURES, FIG_DIR, RES_DIR, SEED, get_split,
                    load_rice, make_lr, make_pipe)

THRESHOLDS = [0.95, 0.90, 0.80]


def prune_correlated(X_train, thr):
    """Greedy: while any |r| > thr, drop the feature with the largest mean |r| to the others."""
    keep = list(X_train.columns)
    corr = X_train.corr().abs()
    while True:
        sub = corr.loc[keep, keep].values.copy()
        np.fill_diagonal(sub, 0)
        if sub.max() <= thr:
            return keep
        pair = np.unravel_index(sub.argmax(), sub.shape)
        mean_abs = sub.mean(axis=1)
        drop = keep[pair[0]] if mean_abs[pair[0]] >= mean_abs[pair[1]] else keep[pair[1]]
        keep.remove(drop)


def vif(X):
    """VIF via R^2 of regressing each standardized feature on the rest."""
    Z = (X - X.mean()) / X.std(ddof=0)
    out = {}
    for c in Z.columns:
        others = Z.drop(columns=c).values
        if others.shape[1] == 0:
            out[c] = 1.0
            continue
        A = np.c_[np.ones(len(Z)), others]
        beta, *_ = np.linalg.lstsq(A, Z[c].values, rcond=None)
        resid = Z[c].values - A @ beta
        r2 = 1 - resid.var() / Z[c].values.var()
        out[c] = 1 / max(1 - r2, 1e-12)
    return pd.Series(out)


def fit_eval(name, feats, Xtr, Xte, ytr, yte, cv):
    Xtr_f, Xte_f = Xtr[feats], Xte[feats]
    if name == "Unregularized LR":
        pipe = make_pipe(make_lr("unreg")); best = "-"
    elif name in ("L2 LR", "L1 LR"):
        kind = name[:2].lower()
        gs = GridSearchCV(make_pipe(make_lr(kind)), {"clf__C": C_GRID}, cv=cv,
                          scoring="accuracy", n_jobs=-1)
        gs.fit(Xtr_f, ytr)
        pipe, best = gs.best_estimator_, f"C={gs.best_params_['clf__C']:.4g}"
    else:  # Random Forest, fixed settings so only the feature set varies
        # Member 3's tuned settings (selected on all 7 features), held fixed so only the feature set varies
        pipe = make_pipe(RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=5,
                                                random_state=SEED, n_jobs=-1))
        best = "n=100, depth=10, leaf=5"
    cv_scores = cross_val_score(pipe, Xtr_f, ytr, cv=cv, scoring="accuracy")
    pipe.fit(Xtr_f, ytr)
    pred, prob = pipe.predict(Xte_f), pipe.predict_proba(Xte_f)[:, 1]
    return dict(model=name, n_features=len(feats), cv_acc_mean=cv_scores.mean(),
                cv_acc_std=cv_scores.std(), test_acc=accuracy_score(yte, pred),
                test_f1=f1_score(yte, pred), test_auc=roc_auc_score(yte, prob),
                hyperparams=best)


def main(path):
    df = load_rice(path)
    Xtr, Xte, ytr, yte = get_split(df)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    sets = {"All 7 features": FEATURES}
    for thr in THRESHOLDS:
        sets[f"|r| <= {thr:.2f}"] = prune_correlated(Xtr, thr)

    rows = []
    for label, feats in sets.items():
        v = vif(Xtr[feats])
        for m in ["Unregularized LR", "L2 LR", "L1 LR", "Random Forest"]:
            r = fit_eval(m, feats, Xtr, Xte, ytr, yte, cv)
            r.update(feature_set=label, max_vif=v.max(),
                     cond_number=np.linalg.cond(((Xtr[feats] - Xtr[feats].mean()) / Xtr[feats].std()).values))
            rows.append(r)
            print(f"{label:16s} {m:18s} test_acc={r['test_acc']:.4f} auc={r['test_auc']:.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(RES_DIR / "feature_removal_results.csv", index=False)
    pd.DataFrame({"feature_set": list(sets),
                  "features_kept": [", ".join(f) for f in sets.values()],
                  "removed": [", ".join(f for f in FEATURES if f not in k) or "-" for k in sets.values()]}
                 ).to_csv(RES_DIR / "feature_sets.csv", index=False)

    # ---- figure: test accuracy and ROC-AUC per model, grouped by feature set
    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]  # Okabe-Ito subset, CVD-safe
    models = res["model"].unique()
    labels = list(sets)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
    for ax, (col, title) in zip(axes, [("test_acc", "Test accuracy"), ("test_auc", "Test ROC-AUC")]):
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            vals = [res[(res.model == m) & (res.feature_set == s)][col].iloc[0] for s in labels]
            ax.bar(np.arange(len(labels)) + i * w - 0.4 + w / 2, vals, w * 0.9,
                   label=m, color=colors[i])
        lo = res[col].min()
        ax.set_ylim(max(0, lo - 0.02), min(1.0, res[col].max() + 0.01))
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([f"{s}\n({len(sets[s])} feat.)" for s in labels], fontsize=8)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Effect of removing highly correlated features (pruning fit on training data only)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_removal_comparison.png", dpi=200)
    print("saved figure + CSVs")


if __name__ == "__main__":
    main(sys.argv[1])
