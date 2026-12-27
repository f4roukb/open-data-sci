# Python Environment — Machine Learning

Classical machine learning on tabular data. The `machine-learning` skill covers framing, splitting, feature engineering, tuning and evaluation; start with one gradient-boosting library and add a second only when model diversity is the point. For large data on an NVIDIA GPU, Falcata is a CUDA fork of LightGBM; it comes with the deep-learning option, so it is in the Deep Learning section.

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
- Package: `category-encoders` (import `category_encoders`)
- Docs: https://contrib.scikit-learn.org/category_encoders/
- Popular extras: none in common use

### PyOD
- When: outlier and anomaly detection — isolation forest, ECOD, COPOD, autoencoders and ensembles behind one API
- Package: `pyod` (import `pyod`)
- Docs: https://pyod.readthedocs.io/en/latest/
- Popular extras: `xgboost`, `suod` (fast ensembles), `torch` (deep detectors; needs the deep-learning option)

### UMAP
- When: non-linear dimensionality reduction for visualising clusters or as features; faster and more structure-preserving than t-SNE on large data
- Package: `umap-learn` (import `umap`)
- Docs: https://umap-learn.readthedocs.io/en/latest/
- Popular extras: `plot` (interactive embedding plots), `parametric-umap` (neural UMAP; needs a deep-learning framework)
