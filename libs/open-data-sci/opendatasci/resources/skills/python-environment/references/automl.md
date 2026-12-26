# Python Environment — AutoML

Libraries that search over models and their hyperparameters automatically. The `automl` skill covers when a search is worth running, how to validate it and what to do with the winner; start with FLAML, and reach for mljar-supervised when a report of every model tried is wanted.

### FLAML
- When: the first AutoML choice for tabular classification and regression — a fast, budget-aware search over LightGBM, XGBoost, random forests, extra trees and linear models that returns the best fitted model with its configuration; accepts any scikit-learn splitter (`GroupKFold`, `TimeSeriesSplit`) as `split_type`
- Package: `flaml` (import `flaml`; `from flaml import AutoML`) — install it with `lightgbm` and `xgboost`: `install_from_pypi(["flaml", "lightgbm", "xgboost"])`, adding `catboost` to have it searched too
- Docs: https://microsoft.github.io/FLAML/docs/Getting-Started
- Popular extras: none to use here — `flaml[automl]`, the extra its docs show, pins `xgboost` below 3 and would downgrade it in the shared environment; installing `lightgbm` and `xgboost` yourself gives the same search

### mljar-supervised
- When: a fuller AutoML run that writes a Markdown report per model (leaderboard, learning curves, feature importance, SHAP plots) into a results folder — useful when the user wants to see what was tried, not only the winner; modes `Explain` (quick, explained), `Perform` (balanced) and `Compete` (thorough, stacked ensembles)
- Package: `mljar-supervised` (import `supervised`; `from supervised.automl import AutoML`)
- Docs: https://supervised.mljar.com/
- Popular extras: none in common use

### statsforecast
- When: automatic statistical forecasting — AutoARIMA, AutoETS, AutoTheta and AutoCES choose their own orders and seasonal settings per series, fast enough for thousands of series, with rolling-origin cross-validation and prediction intervals built in
- Package: `statsforecast` (import `statsforecast`; models in `statsforecast.models`)
- Docs: https://nixtlaverse.nixtla.io/statsforecast/
- Popular extras: none needed (`plotly` for its interactive plots)
