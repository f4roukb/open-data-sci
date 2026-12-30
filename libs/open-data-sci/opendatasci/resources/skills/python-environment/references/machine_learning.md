# Python Environment — Machine Learning

Classical machine learning on tabular data. The `machine-learning` skill covers framing, splitting, feature engineering, tuning and evaluation; start with one gradient-boosting library and add a second only when model diversity is the point.

### scikit-learn
- When: the baseline for everything — preprocessing pipelines, linear and tree models, cross-validation, metrics; its API is the convention the other libraries follow
- Package: `scikit-learn` (import `sklearn`) — preinstalled
- Docs: https://scikit-learn.org/stable/
- Popular extras: none

### LightGBM
- When: the first gradient-boosting choice for large tabular data — fast histogram-based training with native categorical support
- Package: `lightgbm` (import `lightgbm`)
- Docs: https://lightgbm.readthedocs.io/en/stable/
- Popular extras: `scikit-learn` (sklearn estimators), `pandas`, `arrow`, `plotting`

### XGBoost
- When: regularised gradient boosting with a mature scikit-learn interface and strong defaults; a good second model next to LightGBM
- Package: `xgboost` (import `xgboost`)
- Docs: https://xgboost.readthedocs.io/en/stable/
- Popular extras: `scikit-learn`, `pandas`, `plotting`, `dask` (distributed training)

### CatBoost
- When: many high-cardinality categorical features — ordered target statistics avoid leakage — and good results with little tuning
- Package: `catboost` (import `catboost`)
- Docs: https://catboost.ai/docs/en/
- Popular extras: `widget` (training plots in notebooks)

### Falcata
- When: gradient-boosted trees or random forests on large tabular data when the machine has an NVIDIA GPU — a CUDA fork of LightGBM (background and benchmarks: https://mechafauna.ai/blog/falcata-1.3.0). On small data or without a GPU, prefer LightGBM
- Package: `falcata` (import `falcata`, not `lightgbm`; the two can be installed side by side) — needs approval; install `"falcata>=1.4.0"`; Linux x86_64 only
- Use: LightGBM's API and parameters — `falcata.train(params, falcata.Dataset(X, label=y))`, or `falcata.FalcataClassifier`, `FalcataRegressor` and `FalcataRanker` with scikit-learn. Leave `device_type` unset to train on the GPU when one is usable and on the CPU otherwise; the training log says when it picked the GPU
- GPU needs: a Turing (RTX 20 / GTX 16 series) or newer card and driver R580 or newer; no CUDA toolkit
- Docs: https://docs.mechafauna.ai/Falcata/
- Popular extras: `scikit-learn`, `pandas`, `polars`, `plotting`, `multigpu` (training on several GPUs)

### Optuna
- When: hyperparameter search — Bayesian (TPE) sampling with pruning of poor trials, studies you can resume, and plots of parameter importance
- Package: `optuna` (import `optuna`)
- Docs: https://optuna.readthedocs.io/en/stable/
- Popular extras: `optional` (plotting and integration dependencies)

### MLflow
- When: tracking parameters, metrics and artefacts across modelling runs so they can be compared; see the Experiment Tracking with MLflow section for the local setup
- Package: `mlflow` (import `mlflow`)
- Docs: https://mlflow.org/docs/latest/
- Popular extras: none needed locally (`db` for a database backend store, `extras` for optional model flavours)

### imbalanced-learn
- When: rare positive classes — resampling (SMOTE, under-sampling) inside pipelines so it only touches training folds
- Package: `imbalanced-learn` (import `imblearn`)
- Docs: https://imbalanced-learn.org/stable/
- Popular extras: `optional` (pandas and other optional dependencies)

### category-encoders
- When: categorical features beyond one-hot — target, count, hashing, ordinal and other encoders with a scikit-learn interface
- Package: `category-encoders` (import `category_encoders`) — needs approval
- Docs: https://contrib.scikit-learn.org/category_encoders/
- Popular extras: none in common use

### PyOD
- When: outlier and anomaly detection — isolation forest, ECOD, COPOD, autoencoders and ensembles behind one API
- Package: `pyod` (import `pyod`) — needs approval
- Docs: https://pyod.readthedocs.io/en/latest/
- Popular extras: `xgboost`, `suod` (fast ensembles), `torch` (deep detectors; needs the deep-learning option)

### UMAP
- When: non-linear dimensionality reduction for visualising clusters or as features; faster and more structure-preserving than t-SNE on large data
- Package: `umap-learn` (import `umap`)
- Docs: https://umap-learn.readthedocs.io/en/latest/
- Popular extras: `plot` (interactive embedding plots), `parametric-umap` (neural UMAP; needs a deep-learning framework)

### skrub
- When: turning a messy DataFrame into features in one step (`TableVectorizer`): dates, dirty categories, text; also joins on approximate keys
- Package: `skrub` (import `skrub`) — needs approval
- Docs: https://skrub-data.org/stable/
- Popular extras: none in common use

### Feature-engine
- When: feature engineering as scikit-learn transformers that keep DataFrames: imputation, encoding, discretisation, lags, selection
- Package: `feature-engine` (import `feature_engine`) — needs approval
- Docs: https://feature-engine.trainindata.com/en/latest/
- Popular extras: none

### HDBSCAN
- When: density clustering with soft membership and prediction for new points; scikit-learn has a plain `HDBSCAN` of its own
- Package: `hdbscan` (import `hdbscan`) — needs approval
- Docs: https://hdbscan.readthedocs.io/en/latest/
- Popular extras: none

### mlxtend
- When: association rules (market baskets, with `apriori`), stacking, and sequential feature selection
- Package: `mlxtend` (import `mlxtend`) — needs approval
- Docs: https://rasbt.github.io/mlxtend/
- Popular extras: none

### hmmlearn
- When: hidden Markov models: regimes or hidden states in a sequence
- Package: `hmmlearn` (import `hmmlearn.hmm`) — needs approval
- Docs: https://hmmlearn.readthedocs.io/en/stable/
- Popular extras: none

### implicit
- When: recommendations from implicit feedback (clicks, purchases), with ALS and BPR on sparse matrices
- Package: `implicit` (import `implicit`) — needs approval
- Docs: https://benfred.github.io/implicit/
- Popular extras: none in common use

### MAPIE
- When: prediction intervals and sets with guaranteed coverage around any scikit-learn model
- Package: `mapie` (import `mapie`) — needs approval
- Docs: https://mapie.readthedocs.io/en/stable/
- Popular extras: none in common use

### Fairlearn
- When: measuring how a model's errors and rates differ between groups, and reducing the gap
- Package: `fairlearn` (import `fairlearn`) — needs approval
- Docs: https://fairlearn.org/
- Popular extras: none
