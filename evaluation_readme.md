# Nonlinear Model Comparison and Evaluation

## Overview

This contribution compares five classification models:

- Unregularized Logistic Regression
- Ridge Logistic Regression
- Lasso Logistic Regression
- Random Forest
- RBF Support Vector Machine (SVM)

All models use the shared preprocessing pipeline and dataset splits.
Hyperparameter tuning is performed exclusively on training data.

## Requirements

- Python 3.12 (tested with Python 3.12.10)
- Dependencies listed in `requirements-evaluation.txt`

Python 3.14 is not recommended because pandas 2.2.3 does not
provide a compatible precompiled package for that version.

## Environment Setup

Run the following commands in Windows PowerShell from the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-evaluation.txt
```

Verify the environment:

```powershell
python --version
python -m pip check
```

If the virtual environment already exists and the dependencies are
installed, only activation is required.

## Execution

Run the evaluation from the project root:

```sh
python -m src.run_evaluation
```

Alternatively, open and run all cells in:

`notebooks/nonlinear_evaluation.ipynb`

To launch Jupyter Notebook:

```sh
python -m jupyter notebook
```

## Known Warning

The unregularized logistic regression model may produce the following
scikit-learn warning:

```text
UserWarning: Setting penalty=None will ignore the C and l1_ratio parameters
```

This is expected because regularization parameters are irrelevant
for an unregularized model. The warning does not invalidate the
evaluation results.

## Outputs

### Results

| File | Description |
|---|---|
| `model_comparison.csv` | Performance metrics for all five models |
| `test_predictions.csv` | Held-out test labels, predictions, and scores |
| `evaluation_settings.json` | Selected model settings and consistency checks |
| `random_forest_cv.csv` | Random Forest hyperparameter search results |
| `rbf_svm_cv.csv` | RBF SVM hyperparameter search results |
| `lr_coefficients_refit.csv` | Logistic regression coefficient verification |
| `error_analysis.csv` | Classification error analysis |
| `error_overlap.csv` | Error overlap across models |

All result files are saved in the `results/` directory.

### Figures

| File | Description |
|---|---|
| `confusion_matrices.png` | Confusion matrices for all five models |
| `roc_curves.png` | Receiver operating characteristic curves |
| `model_comparison.png` | Model performance comparison |
| `errors.png` | Classification error comparison |

All figures are saved in the `figures/` directory.

## Experimental Results

| Model | Test Accuracy | Mean CV Accuracy |
|---|---:|---:|
| Unregularized Logistic Regression | 91.86% | 93.24% |
| Ridge Logistic Regression | 91.86% | 93.37% |
| Lasso Logistic Regression | 92.13% | 93.41% |
| Random Forest | 91.73% | 92.85% |
| RBF SVM | 91.08% | 93.34% |

Lasso Logistic Regression achieved the highest observed test
accuracy and mean cross-validation accuracy. The nonlinear models
did not outperform logistic regression on the evaluated split.

## Reproducibility and Integration

The evaluation validates the exported dataset splits and refits
the logistic regression models using saved settings. Serialized
joblib model objects are not required.

RBF SVM scores are signed decision values rather than probabilities.

For feature-removal and stability experiments, reusable functions
are available in:

- `src.evaluation`: `evaluate`
- `src.nonlinear_models`: `make_searches`

The held-out test set must not be used for hyperparameter tuning
or feature selection.

Regenerate the evaluation outputs if the shared preprocessing
pipeline, dataset splits, or model settings change.
