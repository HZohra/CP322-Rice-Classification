"""Run the full Member 1 pipeline and export everything teammates need."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent))
import preprocessing as pp

DATA = Path(sys.argv[1])
OUT = Path(sys.argv[2])
RES, FIG = OUT / "results", OUT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

df = pp.load_rice(DATA)
X, y = pp.encode_xy(df)
features = X.columns.tolist()

# ---- Data quality ---------------------------------------------------------
quality = {
    "n_rows": int(df.shape[0]),
    "n_features": int(X.shape[1]),
    "missing_values_total": int(df.isnull().sum().sum()),
    "duplicate_rows": int(df.duplicated().sum()),
    "class_counts": df[pp.TARGET].value_counts().to_dict(),
    "class_proportions": df[pp.TARGET].value_counts(normalize=True).round(4).to_dict(),
    "dtypes": {c: str(t) for c, t in X.dtypes.items()},
}
desc = X.describe().T
desc["skew"] = X.skew()
desc.to_csv(RES / "feature_summary_statistics.csv")

# IQR outlier counts (reported, NOT removed)
q1, q3 = X.quantile(0.25), X.quantile(0.75)
iqr = q3 - q1
outliers = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).sum()
outliers.rename("IQR_outliers").to_csv(RES / "iqr_outlier_counts.csv")
quality["iqr_outliers_per_feature"] = outliers.to_dict()

# ---- Split ---------------------------------------------------------------
X_train, X_test, y_train, y_test = pp.make_split(X, y)
pd.Series(X_train.index, name="row_index").to_csv(RES / "train_indices.csv", index=False)
pd.Series(X_test.index, name="row_index").to_csv(RES / "test_indices.csv", index=False)
split = {
    "test_size": pp.TEST_SIZE, "random_state": pp.RANDOM_STATE, "stratified": True,
    "n_train": len(X_train), "n_test": len(X_test),
    "train_class_proportions": y_train.value_counts(normalize=True).round(4).to_dict(),
    "test_class_proportions": y_test.value_counts(normalize=True).round(4).to_dict(),
}

# ---- Correlation / multicollinearity (training data only) -----------------
corr_train = X_train.corr(method="pearson")
corr_train.to_csv(RES / "correlation_matrix_train.csv")
X.corr().to_csv(RES / "correlation_matrix_full_data_EDA.csv")
pairs90 = pp.high_corr_pairs(corr_train, 0.90)
pairs80 = pp.high_corr_pairs(corr_train, 0.80)
pairs90.to_csv(RES / "high_correlation_pairs_r90.csv", index=False)
pairs80.to_csv(RES / "high_correlation_pairs_r80.csv", index=False)
vif = pp.vif_table(X_train)
vif.to_csv(RES / "vif_train.csv", index=False)
Xs = (X_train - X_train.mean()) / X_train.std(ddof=0)
cond = float(np.linalg.cond(Xs.values))
eig = np.linalg.eigvalsh(np.corrcoef(Xs.values, rowvar=False))

# ---- Figures ---------------------------------------------------------------
plt.figure(figsize=(8, 6.5))
sns.heatmap(corr_train, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
            square=True, cbar_kws={"label": "Pearson r"})
plt.title("Feature Correlation Matrix (Training Set)")
plt.tight_layout(); plt.savefig(FIG / "correlation_heatmap.png", dpi=200); plt.close()

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, f in zip(axes.ravel(), features):
    for cls, col in [("Cammeo", "#d95f02"), ("Osmancik", "#1b9e77")]:
        ax.hist(df.loc[df[pp.TARGET] == cls, f], bins=40, alpha=0.6, label=cls, color=col)
    ax.set_title(f); ax.set_ylabel("Count")
axes.ravel()[-1].axis("off")
axes[0, 0].legend()
plt.suptitle("Feature Distributions by Class")
plt.tight_layout(); plt.savefig(FIG / "feature_distributions.png", dpi=200); plt.close()

plt.figure(figsize=(5, 4))
counts = df[pp.TARGET].value_counts()
bars = plt.bar(counts.index, counts.values, color=["#1b9e77", "#d95f02"])
for b, v in zip(bars, counts.values):
    plt.text(b.get_x() + b.get_width() / 2, v + 20, f"{v}\n({v/len(df):.1%})", ha="center")
plt.ylim(0, counts.max() * 1.18); plt.ylabel("Grains"); plt.title("Class Distribution")
plt.tight_layout(); plt.savefig(FIG / "class_distribution.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(9, 4.5))
Xs_full = (X - X.mean()) / X.std(ddof=0)
ax.boxplot([Xs_full[f] for f in features], tick_labels=features)
ax.set_ylabel("Standardized value"); ax.set_title("Standardized Feature Boxplots (outlier check)")
plt.xticks(rotation=25, ha="right"); plt.tight_layout()
plt.savefig(FIG / "feature_boxplots.png", dpi=200); plt.close()

# ---- Summary for teammates -------------------------------------------------
summary = {
    "feature_names": features,
    "class_encoding": pp.CLASS_ENCODING,
    "scaling": "StandardScaler inside sklearn Pipeline, fit on training folds only",
    "cv": {"type": "StratifiedKFold", "n_splits": pp.CV_FOLDS, "shuffle": True,
           "random_state": pp.RANDOM_STATE},
    "data_quality": quality,
    "split": split,
    "multicollinearity": {
        "pairs_abs_r_ge_0.90": pairs90.round(4).to_dict("records"),
        "pairs_abs_r_ge_0.80_count": int(len(pairs80)),
        "vif": vif.round(2).to_dict("records"),
        "condition_number_standardized_train": round(cond, 2),
        "correlation_matrix_eigenvalues": [round(float(e), 6) for e in eig],
    },
}
(RES / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))
