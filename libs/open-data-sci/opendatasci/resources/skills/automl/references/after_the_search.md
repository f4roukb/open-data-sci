# AutoML — After the Search

- Read the leaderboard, not just the winner: how far apart the top families are says whether the choice matters; when several are within the folds' spread of each other, prefer the simplest or fastest one
- Score the winner once on the held-out test set, with the same metric, next to the baseline's test score; report both, and the validation score, so the optimism of the search is visible
- Look at the winning configuration for warning signs: very deep trees or thousands of estimators on small data suggest it fitted the folds' noise; a winning linear model suggests the signal is simple and the features are where gains lie
- Explain the winner as any model (see the `machine-learning` skill's interpretability reference): SHAP on FLAML's `automl.model.estimator` with the features as FLAML transformed them, or the SHAP plots mljar-supervised writes into each model's folder
- Save what is needed to use and reproduce the model in the workspace: the fitted object (`pickle` the FLAML `automl`, which keeps its preprocessing; mljar-supervised reloads from its `results_path` with `AutoML(results_path=...)`), the search's log or results folder, the seed, the budget and the library versions
- Track the search's outcome as an MLflow run (the winning family and configuration, validation and test scores, the budget) when comparing it with other modelling runs; set up MLflow as described in the `python-environment` skill when that skill is available
- Tell the user what was searched, for how long, how it was validated and how much better than the baseline the winner is on unseen data, in plain words; the families and settings tried matter more to them than the winner's hyperparameters
