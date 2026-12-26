---
name: automl
description: 'Automatic model and hyperparameter search (AutoML): when a search is worth running instead of hand-built models, running a time-budgeted tabular search with FLAML or mljar-supervised, automatic statistical forecasting with statsforecast, validating a search so its winner is not chosen on leaked or reused data, and reading, checking and keeping what it found. Load when the user asks for AutoML, wants the best model quickly, or wants many model families compared on a tabular or forecasting problem.'
---
# AutoML Skill

Automatic model and hyperparameter search: when a search is worth running instead of hand-built models, running a time-budgeted tabular search with FLAML or mljar-supervised, automatic statistical forecasting with statsforecast, validating a search so its winner is not chosen on leaked or reused data, and reading, checking and keeping what it found. A search automates choosing a model, not framing the problem: the `machine-learning` skill's problem framing, splitting and evaluation still apply, and the libraries are installed as the `python-environment` skill's AutoML section describes, when that skill is available.

## When to Use AutoML

- file: references/when_to_use.md

When a search pays off and when hand-built models or a simple baseline serve better, which library fits which problem, and how to size the time budget; load before deciding to run a search.

## Tabular Search

- file: references/tabular_search.md

Running FLAML and mljar-supervised on classification and regression: metrics, time budgets, the model families searched, seeds, logs and results kept in the workspace; load when setting up a search on tabular data.

## Forecasting

- file: references/forecasting.md

statsforecast's automatic models (AutoARIMA, AutoETS, AutoTheta) on one or many series: the data layout, seasonal lengths, rolling-origin cross-validation against a seasonal-naive baseline, and prediction intervals; load when forecasting with automatic model selection.

## Validation & Leakage

- file: references/validation_leakage.md

Matching the search's validation to the real prediction setting (groups, time), keeping a test set the search never sees, preprocessing inside the folds, and why the best validation score is optimistic; load before starting any search.

## After the Search

- file: references/after_the_search.md

Reading the leaderboard and the winning configuration, checking the winner against the baseline and on the held-out test set, explaining it, and saving the model and the search's record; load once a search has finished.
