# Machine Learning — Automated Model Search (AutoML)

**When it helps**
- A search pays off when the framing, the target and the split are settled and the question is which model family and settings predict best; it does not decide what to predict, which rows to use or what counts as leakage
- Fit a simple baseline before any search: the search's winner is only worth its complexity if it clearly beats it, and the baseline tells how much signal there is to find
- Hand-built models may serve better when a specific, explainable family is needed, when the data is small enough that every fold is noisy (a search then mostly fits noise), or when the features, not the model, limit the score
- Falcata's `DiverseEnsemble` comes first for binary classification and regression with an NVIDIA GPU; FLAML looks for the best tabular model within a time budget; mljar-supervised also writes a report of every model it tried. None of them covers text, images or audio. Install them as the `python-environment` skill's AutoML section describes, when that skill is available

**Validation and leakage**
- Keep the test set out of the search: its best validation score was chosen among many and is no longer an honest estimate, more so the longer the search and the smaller the data
- The folds must match the real prediction setting, as for any model:
  - Falcata's `DiverseEnsemble` takes one fold number per row, `fit(X, y, fold_ids=...)`, with each entity's rows in one fold; its folds also train on later data, so don't use it to predict the future
  - FLAML takes a scikit-learn splitter: `split_type=GroupKFold(n_splits=5)` with `groups=...`, or `TimeSeriesSplit(n_splits=5)` on rows sorted by time; it stratifies classification folds by default
  - mljar-supervised takes the folds themselves: `fit(X, y, cv=[(train_idx, valid_idx), ...])` with `validation_strategy={"validation_type": "custom"}`, or `"stratify": True` with its own folds
- Let the library encode and impute, which it does inside each fold; preprocessing fitted on all the training data beforehand leaks validation rows into training
- A search finds and exploits a leaking feature better than a person would, so check the features first, and be suspicious of a score far above the baseline

**Falcata**

- Install with `install_from_pypi(["falcata>=1.4.0"])` (Linux x86_64 only). `DiverseEnsemble` handles binary classification and regression; use FLAML for multiclass
- One `fit` cross-validates many tree families (boosting at several depths, DART, random forest, Extra-Trees, oblivious and oblique trees), weights them on their out-of-fold predictions, drops the ones that do not help and merges the rest into one model
- The core call:

```python
import falcata as flc

automl = flc.DiverseEnsemble(
    task="binary",  # or "regression"
    preset="fast",  # then "standard" (default) or "automl": more families, slower
    nfold=5,
    device_type="cuda",  # "cpu" without an NVIDIA GPU: it does not fall back
    seed=0,
)
automl.fit(X_train, y_train)  # fold_ids=... sets your own folds; see validation
pred = automl.predict(X_test)  # probabilities for binary
model = automl.to_booster()  # one ordinary Falcata model
```

- There is no time limit setting; the preset sets the cost. Median fit times in its authors' benchmark on ten OpenML datasets (RTX 5090) were 10 s, 49 s and 86 s. The two larger presets beat a 120 s FLAML run on 8 of the 10; AutoGluon, which adds neural networks, was more accurate still but far slower to predict
- `imbalance="auto"` (the default) adds class-weighted, resampling, Tomek-link and focal-loss families when the rare class is under 15% of rows (how many depends on the preset), and keeps probabilities calibrated to the real class rate. In its authors' benchmark on ten imbalanced datasets, every preset beat a 120 s FLAML run and AutoGluon's `medium` preset on mean PR-AUC, ROC-AUC and log loss; AutoGluon's `best` preset was slightly better on all three
- `automl.predict_classes(X_test)` applies a threshold tuned on out-of-fold rows; `automl.optimize_threshold(metric="fbeta", beta=2.0)` retunes it, here to favour recall
- Results: `automl.selected_summary()` lists each family with its weight and out-of-fold score
- `falcata.compress(model, method="auto", X_sample=X_train[:4096])` makes the merged model smaller and faster to predict with; save it with `.save(path)`

**FLAML**

```python
from flaml import AutoML

automl = AutoML()
automl.fit(
    X_train,
    y_train,
    task="classification",  # or "regression"
    metric="log_loss",  # "roc_auc", "ap", "f1", "r2", "mae", "rmse", ...
    time_budget=300,  # seconds; always set it
    eval_method="cv",
    n_splits=5,  # or split_type=..., groups=...
    seed=0,
    log_file_name="automl/flaml.log",
)
```

- Install it with `install_from_pypi(["flaml", "lightgbm", "xgboost"])` (add `catboost` to have it searched), never `flaml[automl]`, whose pins would downgrade XGBoost in the shared environment
- `estimator_list` restricts the families: `lgbm`, `xgboost`, `xgb_limitdepth`, `catboost`, `rf`, `extra_tree`, `lrl1` and `lrl2` (classification only), `kneighbor`, `sgd`; only list what is installed
- It encodes `category` and text columns of a DataFrame itself, so don't one-hot encode first; `n_jobs` defaults to every core
- Results: `automl.best_estimator`, `automl.best_config`, `automl.best_loss` (a loss: for `roc_auc` it is 1 − AUC), `automl.best_loss_per_estimator`. Predict through `automl`, which applies its own preprocessing, rather than the bare `automl.model.estimator`
- Inside an active MLflow run it logs its trials there; `mlflow_logging=False` turns that off

**mljar-supervised**

```python
from supervised.automl import AutoML

automl = AutoML(
    results_path="automl/mljar",  # a new folder for each search
    mode="Explain",  # quick; "Perform" is balanced, "Compete" thorough
    total_time_limit=600,  # seconds; the default is an hour
    eval_metric="logloss",  # "auc", "f1", "rmse", "mae", "r2", ...
    random_state=0,
)
automl.fit(X_train, y_train)
```

- `algorithms=[...]` restricts the families (`"Baseline"`, `"Linear"`, `"Random Forest"`, `"LightGBM"`, `"Xgboost"`, ...)
- The results folder's `README.md` holds the leaderboard, with one folder per model; point the user at them. In `automl.get_leaderboard()`, metrics where higher is better are shown negated
- `Compete` adds stacking and ensembles, which score best but are the slowest to predict and the hardest to explain

**Running it**
- Size the budget to the data and the stakes: a short run on a representative sample shows which families compete, and a longer one can then focus on them; tell the user the budget, and run long searches in the background
- Keep logs, results and models in one folder of the workspace, with the seed, the budget and the library versions; a time budget makes reruns differ slightly even with a fixed seed

**After it**
- Read the whole leaderboard: when several families are within the folds' spread, the simplest or fastest is a reasonable choice
- Look at the winner for warning signs: very deep trees or thousands of estimators on small data suggest fitted noise; a winning linear model suggests a simple signal, with gains to be found in the features
- Score the winner once on the test set, beside the baseline, and report both with the validation score, so the optimism of the search is visible
- Save the fitted object (`pickle` FLAML's `automl`; mljar-supervised reloads with `AutoML(results_path=...)`), and track the outcome as an MLflow run when comparing it with other models, if the `python-environment` skill is available to set it up
- Tell the user what was searched, for how long, how it was validated, and how much better than the baseline it is on unseen data; that matters more to them than the winner's settings
