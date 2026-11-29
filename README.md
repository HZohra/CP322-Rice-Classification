# CP322 Group 9: Feature Multicollinearity and Regularization in Rice Classification

Dataset: Rice (Cammeo and Osmancik), 3,810 grains, 7 morphological features (Cinar and Koklu, 2019).

## Repository layout
```
data/          Rice_Cammeo_Osmancik.arff
src/           shared code (arrives from the other branches)
notebooks/     notebooks (arrive from the other branches)
experiments/   feature-removal and coefficient-stability experiments
results/       CSV outputs
figures/       PNG outputs
```

## Feature experiments (`experiments/`)
| File | What it does |
|---|---|
| `common.py` | Loads the ARFF file, decodes byte labels (Osmancik = 1, Cammeo = 0), makes the shared split and model settings |
| `exp_feature_removal.py` | Trains models with and without highly correlated features; writes `results/feature_removal_results.csv`, `results/feature_sets.csv`, `figures/feature_removal_comparison.png` |
| `exp_coef_stability.py` | Refits models on 200 bootstrap resamples of the training set; writes `results/coef_stability_*.csv`, `figures/coef_stability_boxplots.png`, `figures/coef_stability_std.png` |
| `run_all.py` | Runs both experiments |

### Run
```
pip install -r experiments/requirements.txt
cd experiments
python run_all.py ../data/Rice_Cammeo_Osmancik.arff
```
Takes about 40 seconds. Requires numpy, pandas, scipy, scikit-learn and matplotlib (developed with scikit-learn 1.9.1; results also match under 1.8).

### Settings (kept in sync with `src/lr_models.py` and the notebook)
- 80/20 stratified split, `random_state=42` (3,048 train / 762 test); the split indices match `results/lr_train_indices.csv` and `results/lr_test_indices.csv`
- Stratified 5-fold CV, shuffled, seed 42, accuracy scoring
- C grid for L1 and L2: 0.001, 0.01, 0.1, 1, 10, 100, 1000
- Unregularized and L2: lbfgs, 10,000 iterations, tol 1e-8. L1: saga, 50,000 iterations, tol 1e-6
- Random forest in the feature-removal experiment: Member 3's tuned settings (100 trees, max depth 10, min leaf size 5), held fixed across feature sets; the all-features row reproduces `results/model_comparison.csv` from the evaluation contribution
- StandardScaler inside the pipeline, refit on every CV fold and bootstrap resample; the test set is never used for scaling, pruning or tuning

If `src/lr_models.py` or the notebook settings change, update `experiments/common.py` and rerun.

### Reproducibility
Seed 42 is used for the split, CV folds, bootstrap and models. Repeated runs reproduce every reported number; the random forest AUC can differ in the 16th decimal place because of multi-threaded floating-point summation.
