# Machine Learning — Hyperparameter Tuning

- Tuning is usually worth less than better features, better labels or a corrected split; start it once those are settled, and stop when recent trials improve by less than the noise between folds
- The search strategy should match the budget: exhaustive search is only feasible for small spaces; random search and Bayesian optimisation cover large spaces more efficiently
- The search space matters more than the algorithm: sample rates and penalties on a logarithmic scale, tune the few parameters that matter for the model, and widen the range when the best value sits at its edge
- Some parameters trade off against each other (learning rate and number of trees, depth and minimum leaf size) and are better tuned together, or one fixed while early stopping sets the other
- Early stopping uses the validation fold to choose; the score on that same fold is then slightly optimistic, so confirm it on data that played no part
- The wall-clock cost of a search is the product of configurations evaluated and the cost of each evaluation: a representative subsample (stratified by class and any structural variable such as time period or entity) cuts the second, and successive halving, Hyperband or Optuna's pruners stop unpromising trials early; always re-evaluate the winning configurations on the full data, since the best amount of regularisation changes with its size
- Running trials in parallel and giving each model every core at the same time slows both down; divide the cores between them
- The same cross-validation strategy used for model evaluation should be used during tuning to keep estimates consistent; the best score found is biased upwards, more so the more trials were run
- Reporting the distribution of CV scores across configurations, not just the best, gives a clearer picture of sensitivity to hyperparameter choices; a configuration in a broad good region is safer than an isolated peak
- All stochastic components should have fixed random seeds to ensure results are stable across runs, and the winner should still win with other seeds
- Record every tuning trial as an MLflow run (parameters, per-fold CV scores, seed) so the spread across configurations and the winning configuration are reproducible; install and set up MLflow as described in the `python-environment` skill when that skill is available (skip tracking if MLflow isn't importable)
