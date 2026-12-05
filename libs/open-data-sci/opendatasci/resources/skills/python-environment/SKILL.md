---
name: python-environment
description: 'How the Python environment behind code execution works and how to extend it: code runs offline in one shared environment, so packages beyond the preinstalled core stack are added up front with install_python_packages (only trusted packages are allowed). Includes experiment tracking with MLflow and a directory of the other installable libraries with install names, import names and documentation links. Load before importing anything that may not be installed, or when setting up tracking for modelling work.'
---
# Python Environment Skill

How the Python environment behind code execution works and how to extend it: code runs offline in one shared environment, so packages beyond the preinstalled core stack are added up front with `install_python_packages` (only trusted packages are allowed). Includes experiment tracking with MLflow and a directory of the other installable libraries with install names, import names and documentation links. Load before importing anything that may not be installed, or when setting up tracking for modelling work.

## Environment Workflow

- file: references/environment_workflow.md

What is preinstalled, how to check what is available, installing packages before use, keeping to one shared environment, and what to do when a package isn't allowed or an install fails; load before importing a library that may be missing.

## MLflow Experiment Tracking

- file: references/mlflow.md

Installing MLflow and pointing it at a local store in the workspace, logging parameters, metrics and artifacts per run, autologging, comparing runs afterwards, and the gotchas of running offline in fresh interpreters; load when starting modelling work that will compare more than one run.

## Library Directory

- file: references/library_directory.md

Install name, import name, documentation link and a one-line use for every other package that can be installed, grouped by purpose (gradient boosting, tuning, interpretability, forecasting, imbalance, encoding, outliers, graphs, finance); load when choosing which library to install for a task.
