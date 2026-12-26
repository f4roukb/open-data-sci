# AutoML — Validation & Leakage

- Split off the test set before the search starts and never pass it to the search: the search uses its validation folds to choose, so its best validation score has been chosen and is no longer an honest estimate; only the untouched test set gives one
- The search's validation must match the real prediction setting, exactly as hand-built models' must (see the `machine-learning` skill's splitting strategy):
  - Rows from the same entity (a customer, a patient, a store) must not sit on both sides of a split: in FLAML pass `split_type=GroupKFold(n_splits=5)` with `groups=...`; in mljar-supervised build the folds yourself with `GroupKFold` and pass them as `fit(X, y, cv=[(train_idx, valid_idx), ...])` with `validation_strategy={"validation_type": "custom"}`
  - When the model will predict the future, validate on later data than it trains on: sort by time, then use `split_type=TimeSeriesSplit(n_splits=5)` in FLAML or custom time-ordered folds in mljar-supervised; never shuffle time-ordered data
  - With imbalanced classes, stratified folds keep each fold's class mix (FLAML stratifies classification folds by default; mljar-supervised with `"stratify": True` in `validation_strategy`)
- Leakage the search cannot see is still leakage: a feature computed after the prediction time, or a target encoding fitted on all rows, makes every model look better and the search pick the one that exploits it best. Check features before the search, and be suspicious of a validation score far above the baseline
- Let the library do its own encoding and imputation, which happen inside each fold; preprocessing fitted on the whole training set before the search (scaling, imputation, target encoding) leaks validation rows into training
- The more configurations a search tries, the more its best validation score is inflated by luck; this is why the held-out test score usually comes out lower, and why a long search on small data mostly finds noise
