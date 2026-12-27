# Data Science Competitions — Phase 3: Baseline Model

**Planning**
- The point of the baseline is to compress the end-to-end pipeline into something runnable — data load, validation split, training, prediction, submission file — before optimising any single step
- A baseline submitted within the first one or two days establishes the floor and reveals pipeline bugs while they are still cheap to fix
- The baseline doubles as a measurement device: the value of every later improvement is expressed relative to this anchor

**Knowledge & Information**
- A naive baseline (target mean, mode, last-value carry-forward, simple rule keyed off the most predictive column) is the floor against which all subsequent complexity is measured — sometimes it is surprisingly hard to beat, which is itself a strong signal about the problem
- For tabular data, a gradient-boosting model with default settings on raw features is a common first real baseline; for text, TF-IDF with logistic regression or a small pre-trained encoder; for image, a pre-trained backbone with a linear head; for time series, a seasonal-naive or simple boosted-tree lag model — anything quick, reproducible and reasonable does the job
- Submitting the baseline locks in the CV-LB correspondence and provides the reference point for every later experiment
- The baseline's per-fold variance characterises noise floor — compare later models fold by fold against it, since a small gain in every fold is more convincing than a larger one in a single fold

**Tricks**
- Logging baseline metrics across all CV folds (mean, std, per-fold scores) characterises stability and informs how much variance later improvements need to overcome
- Storing OOF predictions and feature importances from the baseline produces an immediate map of which features matter and where the model is uncertain — both feed directly into Phase 4
- A baseline ablation (one feature removed at a time, scored against CV) is cheap when features are few (use groups of features otherwise) and surfaces leakage candidates and dead features before serious feature work begins
- Log the baseline as the first MLflow run, with per-fold scores, their standard deviation and the seed, so every later run is compared against a recorded anchor; setup is in the `python-environment` skill when that skill is available (skip tracking if MLflow isn't importable)
