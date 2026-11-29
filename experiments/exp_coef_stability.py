"""Member 4 - Experiment 2: coefficient stability across bootstrap resamples of the TRAINING set.

C for L1/L2 is chosen once by 5-fold CV on the full training split, then held fixed
across resamples so differences reflect resampling variance, not re-tuning.
Outputs: results/coef_stability_summary.csv, results/coef_bootstrap_raw.csv,
         figures/coef_stability_boxplots.png, figures/coef_stability_std.png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.utils import resample

from common import (C_GRID, FEATURES, FIG_DIR, RES_DIR, SEED, get_split,
                    load_rice, make_lr, make_pipe)

B = 200
MODELS = ["Unregularized", "L2 (Ridge)", "L1 (Lasso)"]
COLORS = {"Unregularized": "#0072B2", "L2 (Ridge)": "#E69F00", "L1 (Lasso)": "#009E73"}


def coefs(pipe):
    return pipe.named_steps["clf"].coef_.ravel()  # on standardized features


def main(path):
    df = load_rice(path)
    Xtr, Xte, ytr, yte = get_split(df)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # one-time tuning on full training split
    best_C, full = {}, {}
    for name, kind in zip(MODELS, ["unreg", "l2", "l1"]):
        if kind == "unreg":
            pipe = make_pipe(make_lr("unreg")); best_C[name] = np.nan
        else:
            gs = GridSearchCV(make_pipe(make_lr(kind)), {"clf__C": C_GRID}, cv=cv,
                              scoring="accuracy", n_jobs=-1).fit(Xtr, ytr)
            best_C[name] = gs.best_params_["clf__C"]
            pipe = make_pipe(make_lr(kind, best_C[name]))
        pipe.fit(Xtr, ytr)
        full[name] = coefs(pipe)
        print(name, "C =", best_C[name])

    # bootstrap
    rng = np.random.RandomState(SEED)
    records = []
    for b in range(B):
        seed_b = rng.randint(0, 2**31 - 1)
        Xb, yb = resample(Xtr, ytr, replace=True, stratify=ytr, random_state=seed_b)
        for name, kind in zip(MODELS, ["unreg", "l2", "l1"]):
            C = 1.0 if kind == "unreg" else best_C[name]
            pipe = make_pipe(make_lr(kind, C)).fit(Xb, yb)
            for f, c in zip(FEATURES, coefs(pipe)):
                records.append(dict(boot=b, model=name, feature=f, coef=c))
    raw = pd.DataFrame(records)
    raw.to_csv(RES_DIR / "coef_bootstrap_raw.csv", index=False)

    # summary
    rows = []
    for name in MODELS:
        for i, f in enumerate(FEATURES):
            v = raw[(raw.model == name) & (raw.feature == f)]["coef"].values
            nz = np.abs(v) > 1e-8
            # sign flip: among resamples where the coefficient is nonzero, share whose sign
            # differs from the full-training-fit sign. Undefined (NaN) if the full fit is exactly 0.
            if abs(full[name][i]) > 1e-8 and nz.any():
                flip = np.mean(np.sign(v[nz]) != np.sign(full[name][i]))
            else:
                flip = np.nan
            rows.append(dict(model=name, feature=f, full_train_coef=full[name][i],
                             boot_mean=v.mean(), boot_std=v.std(ddof=1),
                             ci_low=np.percentile(v, 2.5), ci_high=np.percentile(v, 97.5),
                             sign_flip_rate=flip, nonzero_rate=nz.mean()))
    summ = pd.DataFrame(rows)
    summ.to_csv(RES_DIR / "coef_stability_summary.csv", index=False)
    agg = summ.groupby("model").agg(mean_boot_std=("boot_std", "mean"),
                                    max_boot_std=("boot_std", "max"),
                                    mean_sign_flip=("sign_flip_rate", "mean")).loc[MODELS]
    agg["l2_norm_full_coef"] = [np.linalg.norm(full[m]) for m in MODELS]
    # scale-free variability: average bootstrap std relative to overall coefficient magnitude
    agg["rel_std"] = agg["mean_boot_std"] / agg["l2_norm_full_coef"]
    agg["n_features_selected_full_fit"] = [int((np.abs(full[m]) > 1e-8).sum()) for m in MODELS]
    agg.to_csv(RES_DIR / "coef_stability_model_level.csv")
    print(agg.round(4))

    # ---- figure 1: boxplots of coefficients per feature, per model
    fig, ax = plt.subplots(figsize=(12, 5))
    w = 0.8 / len(MODELS)
    for i, name in enumerate(MODELS):
        data = [raw[(raw.model == name) & (raw.feature == f)]["coef"].values for f in FEATURES]
        pos = np.arange(len(FEATURES)) + i * w - 0.4 + w / 2
        bp = ax.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True,
                        showfliers=False, medianprops=dict(color="black"))
        for patch in bp["boxes"]:
            patch.set_facecolor(COLORS[name]); patch.set_alpha(0.85)
        ax.plot([], [], "s", color=COLORS[name], label=name)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(FEATURES)))
    ax.set_xticklabels([f.replace("_", "\n") for f in FEATURES], fontsize=9)
    ax.set_ylabel("Coefficient (standardized features)")
    ax.set_title(f"Coefficient distribution across {B} bootstrap resamples of the training set")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG_DIR / "coef_stability_boxplots.png", dpi=200)

    # ---- figure 2: bootstrap std per feature
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, name in enumerate(MODELS):
        s = summ[summ.model == name].set_index("feature").loc[FEATURES, "boot_std"]
        ax.bar(np.arange(len(FEATURES)) + i * w - 0.4 + w / 2, s.values, w * 0.9,
               color=COLORS[name], label=name)
    ax.set_xticks(range(len(FEATURES)))
    ax.set_xticklabels([f.replace("_", "\n") for f in FEATURES], fontsize=9)
    ax.set_ylabel("Std. dev. of coefficient across resamples")
    ax.set_title("Coefficient variability (lower = more stable)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG_DIR / "coef_stability_std.png", dpi=200)
    print("saved figures + CSVs")


if __name__ == "__main__":
    main(sys.argv[1])
