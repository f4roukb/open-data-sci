---
name: python-environment
description: 'How the Python environment behind code execution works and how to extend it: code runs in one shared environment whose packages it cannot install itself, so packages beyond the preinstalled core stack are added up front with install_from_pypi (only trusted packages are allowed). Sections, one per area — AutoML, cloud services, data science core, visualisation, database connectivity, deep learning, explainability, finance, graphs, machine learning, time series — list each installable library with when to use it, its package and import names, its documentation and its popular extras. Load before importing anything that may not be installed, when choosing a library for a task, or when setting up experiment tracking.'
metadata:
  app-modes: desktop
---
# Python Environment Skill

How the Python environment behind code execution works and how to extend it: code runs in one shared environment whose packages it cannot install itself, so packages beyond the preinstalled core stack are added up front with `install_from_pypi` (only trusted packages are allowed). Each library section below lists, per library, when it is useful, its package and import names, a link to its latest documentation and its popular extras (install an extra as `"package[extra]"`). Load the section for the area you are working in.

## AutoML

- file: references/automl.md

Falcata, FLAML and mljar-supervised for automatic model and hyperparameter search on tabular data, and statsforecast for automatic forecasting models; load before installing an AutoML library, since FLAML must be installed without its `automl` extra. For when and how to run a search, see the `machine-learning` skill's automated search and forecasting references.

## Cloud Services (AWS)

- file: references/cloud_services_aws.md

boto3, botocore, s3fs and the SageMaker SDK, for code that will run where AWS credentials are available — such as a training job sent to a cloud GPU — since code here has none; load before writing code that talks to AWS.

## Data Science Core

- file: references/data_science_core.md

NumPy, pandas, Polars, PyArrow, SciPy, statsmodels and lxml — mostly preinstalled — for loading, reshaping and computing over data; load when choosing between pandas and Polars, reading an unusual file format, or adding an extra. For how to run an analysis, see the `data-science` skill.

## Data Visualisation

- file: references/data_visualisation.md

Matplotlib, seaborn and Plotly (all preinstalled) and when each fits: static, statistical or interactive figures, and exporting them; load before making figures. For what to show, see the `data-science` skill.

## Database Connectivity

- file: references/database_connectivity.md

DuckDB for SQL over files in the workspace, and SQLAlchemy with PostgreSQL, MySQL, Snowflake, BigQuery and ClickHouse clients for code that will run where the database is reachable; load when the data lives in, or should be queried with, SQL.

## Deep Learning

- file: references/deep_learning.md

JAX, Flax, Optax, PyTorch, Transformers and Sentence Transformers — available only when the deep-learning option is enabled — and when to reach for each; load before installing or importing a deep-learning framework. For building and training models, see the `deep-learning` skill.

## Environment Workflow

- file: references/environment_workflow.md

What is preinstalled, how to check what is available, installing packages before use, keeping to one shared environment, and what to do when a package isn't allowed or an install fails; load before importing a library that may be missing.

## Experiment Tracking with MLflow

- file: references/mlflow.md

Installing MLflow and pointing it at a local store in the workspace, logging parameters, metrics and artifacts per run, autologging, comparing runs afterwards, and the gotchas of fresh interpreters; load when starting modelling work that will compare more than one run.

## Explainability

- file: references/explainability.md

SHAP for attributions on any model and InterpretML for models that are interpretable by design; load when explaining what a model learned or why it made a prediction. For which explanation to trust, see the `machine-learning` skill's interpretability reference.

## Finance

- file: references/finance.md

yfinance for market data, and its network limits here; load before fetching prices or fundamentals. See also the `finance-yahoo-com` and `quantitative-analysis` skills.

## Graphs and Networks

- file: references/graphs_networks.md

NetworkX for building and analysing graphs and deriving graph features; load when the data is relational (who links to whom).

## Machine Learning

- file: references/machine_learning.md

scikit-learn, Falcata (the default for gradient boosting trees, random forests, and diverse tree ensembles), LightGBM (for AMD GPUs, macOS and ARM Linux), XGBoost, CatBoost, Optuna, MLflow, imbalanced-learn, category-encoders, PyOD and UMAP — which to install for which tabular problem; load when choosing a model library or a helper for imbalance, encoding, outliers or tuning. For the modelling workflow, see the `machine-learning` skill.

## Time Series and Forecasting

- file: references/time_series_forecasting.md

statsmodels' time-series models and Prophet, and when each fits; load before forecasting or decomposing a time series. For the analysis itself, see the `quantitative-analysis` skill.
