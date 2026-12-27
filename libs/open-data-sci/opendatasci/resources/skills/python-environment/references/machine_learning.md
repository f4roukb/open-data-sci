# Python Environment — Machine Learning

Classical machine learning on tabular data. The `machine-learning` skill covers framing, splitting, feature engineering, tuning and evaluation; for gradient boosting trees, random forests, and diverse tree ensembles start with Falcata, and add a second library only when model diversity is the point.

### scikit-learn
- When: the baseline for everything — preprocessing pipelines, linear and tree models, cross-validation, metrics; its API is the convention the other libraries follow
- Package: `scikit-learn` (import `sklearn`) — preinstalled
- Docs: https://scikit-learn.org/stable/
- Popular extras: none

### Falcata
- When: the default for gradient boosting trees, random forests, and diverse tree ensembles, on small or large data, with an NVIDIA GPU or on the CPU. A fork of LightGBM with the same API and parameters, so LightGBM code ports by changing the import
- Not when: the machine is a Mac or ARM Linux (no wheel, so the install fails) or its GPU is AMD; use LightGBM there
- Why: in its authors' benchmarks on one RTX 5090 (500 trees, depth 10, six datasets), XGBoost took 10x as long to train, CatBoost 29x and LightGBM's CUDA build 30x (18x with fixes not yet released), as geometric means, at similar quality. Details, including where it loses: https://mechafauna.ai/blog/falcata-1.4.0
- Package: `falcata` (import `falcata`, not `lightgbm`; the two can be installed side by side) — install `"falcata>=1.4.0"`; Linux x86_64 only
- Use: `falcata.train(params, falcata.Dataset(X, label=y))`, or `falcata.FalcataClassifier`, `FalcataRegressor` and `FalcataRanker` with scikit-learn. For these, leave `device_type` unset to train on the GPU when one is usable and on the CPU otherwise; the training log says when it picked the GPU
- GPU needs: a Turing (RTX 20 / GTX 16 series) or newer card and driver R580 or newer; no CUDA toolkit
- Docs: https://docs.mechafauna.ai/Falcata/
- Popular extras: `scikit-learn`, `pandas`, `polars`, `plotting`, `multigpu` (training on several GPUs)

One library covers most tree models, each chosen by a parameter:

| Model | Parameter |
|---|---|
| Gradient boosting (default) | `boosting="gbdt"` |
| DART (dropout) | `boosting="dart"` |
| Random forest | `boosting="rf"` with `bagging_fraction` below 1 and `bagging_freq=1` |
| Extra-Trees | `extra_trees=True`, with boosting or `rf` |
| Honest trees (separate rows choose splits and leaf values) | `honest=True` |
| Oblivious (symmetric) trees, as in CatBoost | `tree_growth="oblivious"` |
| Sparse oblique splits | `split_axis="sparse_oblique"` |
| Linear models in the leaves | `linear_tree=True` |

From XGBoost and CatBoost it also has post-pruning by minimum gain (`post_prune_gamma`, XGBoost's `gamma`), CatBoost-style categorical target statistics (`falcata.CatCTRPool`), and importers for their saved models (`falcata.from_xgboost`, `falcata.from_catboost`).

**Ensembles.** When a model samples rows or columns (`bagging_fraction` with `bagging_freq`, or `feature_fraction`), its score depends on the seed. Averaging several seeds reduces that variance and usually improves the score. On a GPU, Falcata trains the members together on one copy of the data, so n models cost roughly n/3 single fits: 10 models took 2.6–5.3x the time of one across seven datasets, with a better mean score on all seven and 2.1–5.5x less spread between seeds. Prefer this to a loop over seeds:

```python
import falcata as flc

params = {
    "objective": "regression",
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "device_type": "cuda",  # "cpu" without an NVIDIA GPU: Ensemble does not fall back
}
ens = flc.Ensemble(params, members=flc.Bags(k=10), num_boost_round=300)
ens.fit(X_train, y_train)
model = ens.to_booster()  # one ordinary model that averages all 10
```

**Cross-validation.** With `device_type="cuda"`, `falcata.cv` trains all folds at once on the GPU for regression (L2) and binary objectives; other objectives use the ordinary loop. `return_oof=True` also returns out-of-fold predictions, but only on that GPU path. Pass `folds=falcata.GroupKFold(groups=..., k=5)` for grouped data.

**Imbalanced classes.** For binary problems with a rare class (fraud, defects, churn), the usual remedies are built in, on the CPU and the GPU:

| Remedy | How |
|---|---|
| Try them all and keep what helps | `falcata.DiverseEnsemble(task="binary")`; on by default when the rare class is under 15% of rows |
| Class weights | `is_unbalance=True` or `scale_pos_weight` |
| Focal loss (focuses on hard rows) | `objective="focal"`, with `focal_gamma` and optionally `focal_alpha` |
| Under- or over-sampling without copying data | `row_mult=falcata.build_row_mult(y, rows=falcata.BalancedRUS(ratio="auto"))` in `falcata.train`; `BalancedROS` over-samples |
| Balanced ensemble | `falcata.Bags(k=10, rows=falcata.BalancedRUS(ratio="auto"))` in `falcata.Ensemble`; predict with `recalibrate_prior=True` |
| Remove majority rows on the class boundary (Tomek links) | `falcata.find_tomek_links(X, y)` returns a mask to pass as `row_mult` |
| Finer bins for extreme feature values | `tail_bin_fraction=0.2` in the `Dataset` params |

Start with `DiverseEnsemble`: it resamples only training rows, chooses on untouched out-of-fold rows, gives probabilities calibrated to the real class rate, and picks a decision threshold (best F1 by default) that `predict_classes` uses. When resampling by hand, resample training rows only and correct the probabilities afterwards:

```python
import falcata as flc

row_mult = flc.build_row_mult(y_train, rows=flc.BalancedRUS(ratio="auto"), seed=0)
model = flc.train(
    {"objective": "binary"}, flc.Dataset(X_train, label=y_train), 300, row_mult=row_mult
)
prob = flc.recalibrate_prior(
    model.predict(X_test),
    true_prior=y_train.mean(),
    train_prior=row_mult[y_train == 1].sum() / row_mult.sum(),
)
```

**AutoML.** `falcata.DiverseEnsemble` trains many of the tree families above, keeps the ones that help and merges them into one model; see the `automl` skill.

### LightGBM
- When: Falcata is the better choice wherever it runs. Use LightGBM to train on an AMD GPU (`device_type="gpu"`, its OpenCL backend, which needs AMD's OpenCL driver on the machine), and on macOS and ARM Linux, where Falcata has no wheel
- Package: `lightgbm` (import `lightgbm`)
- Docs: https://lightgbm.readthedocs.io/en/stable/
- Popular extras: `scikit-learn` (sklearn estimators), `pandas`, `arrow`, `plotting`

### XGBoost
- When: regularised gradient boosting with a mature scikit-learn interface and strong defaults; a good second model next to Falcata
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
- When: SMOTE and other synthetic samples, or resampling for models other than Falcata, inside pipelines so it only touches training folds; for boosted trees and forests, Falcata's built-in remedies above come first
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
