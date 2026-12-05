# Python Environment — Library Directory

Install each with `install_python_packages` (use the install name); import with the import name. Links are the documentation to consult for exact API details.

**Gradient boosting**
- LightGBM — install `lightgbm`, import `lightgbm`; fast histogram-based boosting with native categorical support; https://lightgbm.readthedocs.io/
- XGBoost — install `xgboost`, import `xgboost`; regularised boosting with a scikit-learn interface; https://xgboost.readthedocs.io/
- CatBoost — install `catboost`, import `catboost`; ordered boosting with strong categorical handling and good defaults; https://catboost.ai/docs/

**Tuning and tracking**
- Optuna — install `optuna`, import `optuna`; Bayesian search with pruning, studies and visualisations; https://optuna.readthedocs.io/
- MLflow — install `mlflow`, import `mlflow`; experiment tracking, see the MLflow reference; https://mlflow.org/docs/latest/

**Interpretability**
- SHAP — install `shap`, import `shap`; Shapley-value explanations for tree, linear and deep models; https://shap.readthedocs.io/

**Forecasting**
- Prophet — install `prophet`, import `prophet`; trend and seasonality decomposition with holidays for business time series; https://facebook.github.io/prophet/

**Imbalance, encoding and outliers**
- imbalanced-learn — install `imbalanced-learn`, import `imblearn`; fold-safe resampling pipelines; https://imbalanced-learn.org/
- category-encoders — install `category-encoders`, import `category_encoders`; target, count, hashing and other categorical encoders; https://contrib.scikit-learn.org/category_encoders/
- PyOD — install `pyod`, import `pyod`; outlier and anomaly detection algorithms; https://pyod.readthedocs.io/

**Dimensionality reduction and graphs**
- UMAP — install `umap-learn`, import `umap`; non-linear embedding for visualisation and clustering; https://umap-learn.readthedocs.io/
- NetworkX — install `networkx`, import `networkx`; graph construction and analysis; https://networkx.org/documentation/stable/

**Finance**
- yfinance — install `yfinance`, import `yfinance`; market data from Yahoo Finance; it needs network access, which code execution does not have, so use it only where the deployment provides network access, otherwise work from data files; https://ranaroussi.github.io/yfinance/

**Preinstalled core stack**
- numpy, pandas, polars, duckdb, scipy, scikit-learn, statsmodels, matplotlib, seaborn, plotly, lxml are already present; documentation: https://numpy.org/doc/, https://pandas.pydata.org/docs/, https://docs.pola.rs/, https://duckdb.org/docs/, https://docs.scipy.org/doc/scipy/, https://scikit-learn.org/stable/, https://www.statsmodels.org/stable/, https://matplotlib.org/stable/, https://seaborn.pydata.org/, https://plotly.com/python/

**Deep-learning stack (only when the deep-learning extra is in use)**
- torch (https://pytorch.org/docs/stable/), jax (https://docs.jax.dev/), flax (https://flax.readthedocs.io/), optax (https://optax.readthedocs.io/), transformers (https://huggingface.co/docs/transformers) and sentence-transformers (https://sbert.net/) are part of the environment only with the extra; without it they are not installable, so a task that needs them should say so and use scikit-learn or gradient boosting instead
