---
name: python-environment
description: 'How the Python environment behind code execution works and how to extend it: code runs in one shared environment whose packages it cannot install itself, so packages beyond the preinstalled core stack are added up front with install_from_pypi (everyday packages at once, any other once the user approves). Sections, one per area — apps, AutoML, cloud services, data science core, visualisation, databases, deep learning, documents, explainability, finance, geospatial, graphs, Hugging Face, images and audio, machine learning, natural language, optimisation, sciences, statistics, time series — list each library with when to use it, its package and import names, its documentation and its popular extras. Load before importing anything that may not be installed, when choosing a library for a task, or when setting up experiment tracking.'
metadata:
  app-modes: desktop
---
# Python Environment Skill

How the Python environment behind code execution works and how to extend it: code runs in one shared environment whose packages it cannot install itself, so packages beyond the preinstalled core stack are added up front with `install_from_pypi`: the trusted packages, which are those listed below without "needs approval", at once, and any other once the user approves. Each library section below lists, per library, when it is useful, its package and import names, whether it needs approval, a link to its latest documentation and its popular extras (install an extra as `"package[extra]"`). Load the section for the area you are working in.

## Apps and Dashboards

- file: references/apps_dashboards.md

Streamlit, Dash, Gradio and Panel, and how to show the user an app; load before building a dashboard, a demo or any app the user opens in a browser.

## AutoML

- file: references/automl.md

FLAML and Falcata for automatic model and hyperparameter search on tabular data, and statsforecast for automatic forecasting models; load before installing an AutoML library, since FLAML must be installed without its `automl` extra. For when and how to run a search, see the `machine-learning` skill's automated search and forecasting references.

## Cloud Services (AWS)

- file: references/cloud_services_aws.md

boto3, botocore, s3fs and the SageMaker SDK, for code that will run where AWS credentials are available — such as a training job sent to a cloud GPU — since code here has none; load before writing code that talks to AWS.

## Data Science Core

- file: references/data_science_core.md

NumPy, pandas, Polars, PyArrow, SciPy, statsmodels and lxml — mostly preinstalled — for loading, reshaping and computing over data, and on demand Dask, xarray, HDF5, NetCDF, Zarr and Delta files, Numba, SymPy, data validation, record matching, web requests and HTML parsing; load when choosing between pandas and Polars, reading an unusual file format, checking data quality, or adding an extra. For how to run an analysis, see the `data-science` skill.

## Data Visualisation

- file: references/data_visualisation.md

Matplotlib, seaborn and Plotly (preinstalled) and when each fits: static, statistical or interactive figures, and exporting them; also Altair, Bokeh, plotnine, HoloViews, Datashader and Great Tables; load before making figures. For what to show, see the `data-science` skill.

## Database Connectivity

- file: references/database_connectivity.md

DuckDB for SQL over files in the workspace, and SQLAlchemy with PostgreSQL, MySQL, SQL Server, Oracle, Snowflake, BigQuery, ClickHouse and Trino clients for code that will run where the database is reachable; load when the data lives in, or should be queried with, SQL.

## Deep Learning

- file: references/deep_learning.md

JAX, Flax, Optax, PyTorch, Transformers and Sentence Transformers, and on demand the libraries around them (torchvision, timm, Lightning, PEFT, Diffusers, Keras, TensorFlow, ...) — available only when the deep-learning option is enabled — and when to reach for each; load before installing or importing a deep-learning framework. For building and training models, see the `deep-learning` skill.

## Documents and Reports

- file: references/documents_reports.md

python-docx, python-pptx, ReportLab, pdfplumber, pypdf, PyMuPDF, Jinja and tabulate; load to extract data from PDFs or Word files, or to write a report as Word, PowerPoint or PDF.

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

yfinance for market data, and its network limits here, QuantLib for pricing and PyPortfolioOpt for portfolios; load before fetching prices or fundamentals, pricing instruments or choosing weights. See also the `finance-yahoo-com` and `quantitative-analysis` skills.

## Geospatial

- file: references/geospatial.md

GeoPandas, Shapely, pyproj, Rasterio, Folium and H3; load when the data has coordinates, addresses, regions or satellite images, or the user wants a map.

## Graphs and Networks

- file: references/graphs_networks.md

NetworkX, and igraph for large graphs, for building and analysing graphs and deriving graph features; load when the data is relational (who links to whom).

## Hugging Face Data

- file: references/huggingface.md

Datasets and the Hub client, for loading data and files from the Hugging Face Hub; for choosing a dataset or model, see the `huggingface-co` skill.

## Images and Audio

- file: references/images_audio.md

Pillow, OpenCV, scikit-image, imageio, librosa and SoundFile; load when the data is pictures, video or sound.

## Machine Learning

- file: references/machine_learning.md

scikit-learn, LightGBM, XGBoost, CatBoost, Falcata (gradient boosting on an NVIDIA GPU), Optuna, MLflow, imbalanced-learn, category-encoders, PyOD, UMAP, skrub, Feature-engine, HDBSCAN, mlxtend, implicit, MAPIE and Fairlearn — which to install for which tabular problem; load when choosing a model library or a helper for imbalance, encoding, outliers, clustering, recommendations, prediction intervals, fairness or tuning. For the modelling workflow, see the `machine-learning` skill.

## Natural Language

- file: references/natural_language.md

spaCy, NLTK, Gensim and wordcloud, and where their models and corpora come from; load when working with text.

## Optimisation and Simulation

- file: references/optimisation_simulation.md

CVXPY, OR-Tools, PuLP, Pyomo, HiGHS and SimPy; load for scheduling, routing, allocation or any best decision under constraints, or to simulate a process.

## Sciences

- file: references/science.md

Biopython, Scanpy, RDKit and Astropy; load when the data comes from biology, chemistry or astronomy.

## Statistics

- file: references/statistics.md

PyMC and ArviZ for Bayesian models, lifelines for survival analysis, and Pingouin for common tests with effect sizes; load when statsmodels and SciPy aren't enough.

## Time Series and Forecasting

- file: references/time_series_forecasting.md

statsmodels' time-series models, Prophet, Darts, MLForecast, pmdarima and arch, and tsfresh, ruptures and STUMPY for features, change points and patterns; load before forecasting, decomposing or segmenting a time series. For the analysis itself, see the `quantitative-analysis` skill.
