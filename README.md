# CP322 Group 9: Feature Multicollinearity and Regularization in Rice Classification

## Project Overview

This project investigates the effects of feature correlation,
multicollinearity, regularization, and model complexity on
rice variety classification.

Five machine learning models are evaluated:

- Unregularized Logistic Regression
- Ridge Logistic Regression (L2)
- Lasso Logistic Regression (L1)
- Random Forest
- RBF-kernel Support Vector Machine (SVM)

Additional experiments investigate the effects of removing
highly correlated features and the stability of logistic
regression coefficients.

## Dataset

Rice (Cammeo and Osmancik)

- Total samples: 3,810
- Morphological features: 7
- Cammeo: 1,630 samples
- Osmancik: 2,180 samples
- Training set: 3,048 samples (80%)
- Testing set: 762 samples (20%)

The seven morphological features are:

- Area
- Perimeter
- Major Axis Length
- Minor Axis Length
- Eccentricity
- Convex Area
- Extent

Class encoding:

- Cammeo = 0 (negative class)
- Osmancik = 1 (positive class)

Dataset source:
https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik

## Repository Structure

```text
CP322-Rice-Classification/
├── data/
│   ├── Rice_Cammeo_Osmancik.arff
│   └── Citation_Request.txt
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── run_preprocessing.py
│   ├── lr_models.py
│   ├── nonlinear_models.py
│   ├── evaluation.py
│   └── run_evaluation.py
├── notebooks/
│   ├── preprocessing.ipynb
│   ├── logistic_regression.ipynb
│   └── nonlinear_evaluation.ipynb
├── experiments/
│   ├── common.py
│   ├── exp_feature_removal.py
│   ├── exp_coef_stability.py
│   ├── run_all.py
│   └── requirements.txt
├── models/
├── results/
├── figures/
├── README.md
├── evaluation_readme.md
├── requirements.txt
├── requirements-evaluation.txt
└── .gitignore
```

## Requirements

- Python 3.12 (recommended)
- Dependencies listed in `requirements.txt`

The nonlinear evaluation was successfully tested using
Python 3.12.10 and scikit-learn 1.8.0.

Python 3.14 is not recommended because pandas 2.2.3
does not provide a compatible precompiled package
for that version.

## Environment Setup

Run the following commands in Windows PowerShell
from the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the installation:

```powershell
python --version
python -m pip check
```

If PowerShell prevents virtual environment activation,
run the following command and activate the environment again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

For macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

All project dependencies are maintained in the root
`requirements.txt` file.

## Running the Project

Execute the following stages in order from the project root.

### 1. Data Preprocessing and Feature Analysis

```sh
python -m src.run_preprocessing data/Rice_Cammeo_Osmancik.arff .
```

Alternatively, run all cells in:

`notebooks/preprocessing.ipynb`

This stage performs:

- Dataset loading and validation
- Exploratory data analysis
- Class distribution analysis
- Feature correlation analysis
- Multicollinearity assessment
- Stratified train/test splitting
- Export of shared dataset indices

### 2. Logistic Regression

Launch Jupyter Notebook:

```sh
python -m jupyter notebook
```

Open and run all cells in:

`notebooks/logistic_regression.ipynb`

This stage performs:

- Unregularized logistic regression
- Ridge (L2) regularization
- Lasso (L1) regularization
- Hyperparameter tuning
- Coefficient and sparsity analysis
- Export of model settings and dataset indices

Save the notebook after execution.

### 3. Nonlinear Model Comparison and Evaluation

```sh
python -m src.run_evaluation
```

Alternatively, run all cells in:

`notebooks/nonlinear_evaluation.ipynb`

This stage performs:

- Random Forest hyperparameter tuning
- RBF SVM hyperparameter tuning
- Comparison of all five classification models
- Held-out test evaluation
- Confusion matrix and ROC analysis
- Sample-level error analysis
- Pairwise error overlap analysis

Additional implementation details are available in
[evaluation_readme.md](evaluation_readme.md).

### 4. Feature-Removal and Coefficient-Stability Experiments

```sh
python experiments/run_all.py data/Rice_Cammeo_Osmancik.arff
```

The experiments can also be executed individually:

```sh
python experiments/exp_feature_removal.py data/Rice_Cammeo_Osmancik.arff
python experiments/exp_coef_stability.py data/Rice_Cammeo_Osmancik.arff
```

These experiments investigate:

- Removal of highly correlated features
- Changes in classification performance
- Changes in multicollinearity
- Coefficient stability across bootstrap resamples
- Effects of L1 and L2 regularization

## Experimental Methodology

All model comparisons use the shared dataset split.

- Stratified 80/20 train/test split
- Random seed: 42
- Stratified five-fold cross-validation
- Shuffling enabled during cross-validation
- Mean cross-validation accuracy for model selection
- Hyperparameter tuning performed on training data only
- StandardScaler fitted within applicable model pipelines
- Held-out test data reserved for final evaluation

Precision, recall, and F1-score use binary averaging,
with Osmancik as the positive class.

ROC-AUC uses positive-class probabilities for logistic
regression and Random Forest, and decision-function
scores for RBF SVM.

## Hyperparameter Settings

### Logistic Regression

The regularization parameter C is selected from:

```text
0.001, 0.01, 0.1, 1, 10, 100, 1000
```

Selected settings:

| Model | C | Solver |
|---|---:|---|
| Unregularized | None (no penalty) | lbfgs |
| Ridge | 100 | lbfgs |
| Lasso | 1 | saga |

### Nonlinear Models

| Model | Selected Hyperparameters |
|---|---|
| Random Forest | n_estimators=100, max_depth=10, min_samples_leaf=5 |
| RBF SVM | C=10, gamma=scale, kernel=rbf |

The Random Forest search evaluates 12 hyperparameter
combinations, while the RBF SVM search evaluates 16.

## Experimental Results

| Model | Test Accuracy | Mean CV Accuracy | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Unregularized LR | 91.86% | 93.24% | 93.02% | 97.59% |
| Ridge LR | 91.86% | 93.37% | 93.02% | 97.58% |
| Lasso LR | 92.13% | 93.41% | 93.20% | 97.52% |
| Random Forest | 91.73% | 92.85% | 92.91% | 97.37% |
| RBF SVM | 91.08% | 93.34% | 92.33% | 95.41% |

Lasso Logistic Regression achieved the highest observed
test accuracy and mean cross-validation accuracy.

Neither nonlinear model provided an observed accuracy
advantage over Lasso on the evaluated dataset split.

The performance differences were relatively small,
and statistical significance was not established.

## Feature Experiments

### Feature Removal

The feature-removal experiment compares classification
performance and multicollinearity before and after
removing highly correlated features.

Correlation thresholds:

- 0.95
- 0.90
- 0.80

Feature subsets are determined using the training set
before cross-validation. Feature selection is not
independently repeated within each cross-validation fold.

The Random Forest hyperparameters remain fixed across
the compared feature subsets.

### Coefficient Stability

The coefficient-stability experiment refits logistic
regression models on 200 stratified bootstrap resamples
of the training set.

It compares:

- Coefficient variability
- Coefficient shrinkage
- Coefficient sparsity
- Effects of regularization

Both experiments use the shared split and random seed.

If the shared logistic regression settings change,
update `experiments/common.py` accordingly and rerun
the experiments.

## Generated Outputs

### Results

The `results/` directory contains:

- Dataset summaries and correlation matrices
- Shared train/test indices
- Logistic regression settings and coefficients
- Hyperparameter search results
- Classification performance metrics
- Held-out test predictions
- Error analysis and error overlap
- Feature-removal results
- Coefficient-stability results

### Figures

The `figures/` directory contains:

- Class distributions and feature distributions
- Correlation heatmaps and feature boxplots
- Logistic regression coefficient paths
- Regularization and sparsity comparisons
- Confusion matrices and ROC curves
- Model performance and error comparisons
- Feature-removal comparisons
- Coefficient-stability visualizations

### Models

The `models/` directory contains exported logistic
regression model objects.

The nonlinear evaluation refits the logistic regression
models using saved settings instead of loading serialized
model objects.

## Known Warning

The unregularized logistic regression model may produce
the following scikit-learn warning:

```text
UserWarning: Setting penalty=None will ignore the C and l1_ratio parameters
```

This is expected because regularization parameters are
irrelevant for an unregularized model. This warning
does not by itself invalidate the evaluation results.

## Reproducibility

The project uses a fixed random seed and shared
dataset indices to ensure consistent model comparisons.

Regenerate the results and figures if any of the following
change:

- Dataset
- Preprocessing pipeline
- Training/testing split
- Model hyperparameters
- Model implementation
- Experimental methodology

Cross-validation scores for tuned models represent
model-selection performance rather than independent
nested cross-validation estimates.

The held-out test set must not be used to tune model
hyperparameters or select features.

## Dataset Citation

Cinar, I. and Koklu, M. (2019).
Classification of Rice Varieties Using Artificial
Intelligence Methods.

International Journal of Intelligent Systems and
Applications in Engineering, 7(3), 188-194.

https://doi.org/10.18201/ijisae.2019355381

Additional citation information is provided in
`data/Citation_Request.txt`.

## Course Information

- Course: CP322 - Machine Learning
- Institution: Wilfrid Laurier University
- Term: Fall 2026
- Group: 9
