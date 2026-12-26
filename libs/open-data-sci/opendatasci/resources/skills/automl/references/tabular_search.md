# AutoML — Tabular Search

## FLAML

- Install with `install_from_pypi(["flaml", "lightgbm", "xgboost"])` (add `catboost` to have it searched), never `flaml[automl]`, whose pins would downgrade XGBoost in the shared environment
- The core call:

```python
from flaml import AutoML

automl = AutoML()
automl.fit(
    X_train,
    y_train,
    task="classification",  # or "regression"
    metric="roc_auc",  # "log_loss", "f1", "accuracy", "r2", "mae", "rmse", ...
    time_budget=300,  # seconds; always set it
    eval_method="cv",
    n_splits=5,  # or split_type=GroupKFold(5), groups=...; see validation
    estimator_list=["lgbm", "xgboost", "rf", "extra_tree", "lrl1"],
    seed=0,
    log_file_name="automl/flaml.log",
    verbose=1,
)
```

- `X_train` can be a pandas DataFrame with categorical (`category` dtype) and text columns; FLAML encodes them itself, so do not one-hot encode first
- Restrict `estimator_list` to what is installed and wanted: `lgbm`, `xgboost`, `xgb_limitdepth`, `catboost`, `rf`, `extra_tree`, `lrl1` and `lrl2` (logistic regression, classification only), `kneighbor`, `sgd`
- `metric` sets what is optimised, so choose the one that matches the decision the model supports (see the `machine-learning` skill's evaluation reference); with class imbalance, prefer `roc_auc`, `ap` or `log_loss` over `accuracy`
- `n_jobs` defaults to every core; pass a smaller number when the machine is shared with other work
- Results: `automl.best_estimator` (family name), `automl.best_config` (its hyperparameters), `automl.best_loss` (a loss: for `roc_auc` it is 1 − AUC), `automl.best_loss_per_estimator`, and `automl.model.estimator`, the fitted underlying model (e.g. an `XGBClassifier`); `automl.predict` and `automl.predict_proba` apply FLAML's own preprocessing first, so predict through `automl`, not the bare estimator, on raw data
- Inside an active MLflow run, FLAML can log its trials there; pass `mlflow_logging=False` to keep the run clean when tracking yourself

## mljar-supervised

- The core call:

```python
from supervised.automl import AutoML

automl = AutoML(
    results_path="automl/mljar",  # in the workspace; it writes a folder per model
    mode="Explain",  # "Explain" quick, "Perform" balanced, "Compete" thorough
    total_time_limit=600,  # seconds; the default is an hour
    eval_metric="auc",  # "logloss", "f1", "accuracy", "rmse", "mae", "r2", ...
    algorithms=["Baseline", "Linear", "LightGBM", "Xgboost", "Random Forest"],
    random_state=0,
)
automl.fit(X_train, y_train)
```

- `results_path` must not already hold another run's results: use a new folder per search
- Each model gets a `README.md` with its metrics and plots, and the folder's `README.md` holds the leaderboard; point the user at them rather than copying them out
- `automl.get_leaderboard()` returns the leaderboard as a DataFrame; for metrics where higher is better (AUC, F1, accuracy, R²), `metric_value` is shown negated, because mljar minimises
- `Compete` mode adds stacking and ensembles, which score best but are the hardest to explain and the slowest to predict; use it only when the user wants the top score and accepts that

## Both

- Keep everything a search writes (logs, results folders, saved models) in a folder of the workspace such as `automl/`, so it can be found and inspected later
- Fix seeds (`seed`, `random_state`) so a rerun gives the same result, and record the library versions with the results
- Search on a representative sample first when the data is large, then rerun only the competitive families on the full data
