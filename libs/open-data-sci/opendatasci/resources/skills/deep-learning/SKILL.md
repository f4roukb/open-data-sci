---
name: deep-learning
description: 'A JAX/Flax NNX/Optax-based playbook for deep learning: when it''s the right tool, the library stack and its primitives, architecture selection, training loop design, regularisation, tuning, and evaluation. Load the reference for the piece of the workflow you''re actively working on.'
---
# Deep Learning Skill

A JAX/Flax NNX/Optax-based playbook for deep learning: when it's the right tool, the library stack and its primitives, architecture selection, training loop design, regularisation, tuning, and evaluation. Load the reference for the piece of the workflow you're actively working on.

## Library Stack

- file: references/library_stack.md

Pointers to the JAX, Flax NNX, and Optax documentation that underpin this skill's approach; load for quick reference to the canonical docs.

## When to Use Deep Learning

- file: references/when_to_use.md

When data structure, volume, and available transfer-learning checkpoints favour a neural approach versus scikit-learn or gradient boosting; load before committing to deep learning as the modelling approach.

## scikit-learn MLP

- file: references/sklearn_mlp.md

When a shallow `MLPClassifier`/`MLPRegressor` inside the sklearn ecosystem is the right level of complexity, and its monitoring and early-stopping options; load for a quick neural baseline that doesn't need the JAX stack.

## JAX Fundamentals

- file: references/jax_fundamentals.md

Functional purity and PRNG key handling, the core transformations (`jit`, `grad`, `vmap`, `scan`), and JAX's array and dtype semantics; load before writing any JAX model code.

## Flax NNX: Defining Models

- file: references/flax_nnx.md

Module basics, built-in layers, state management, and train/eval mode switching in Flax NNX; load while defining or modifying a model architecture.

## Optax: Optimisation and Schedules

- file: references/optax.md

Optimiser selection, learning rate schedules, gradient transformations, loss functions, and optimiser state management via Optax; load while setting up or adjusting the optimisation pipeline.

## Training Loop Design

- file: references/training_loop.md

Standard training step and epoch structure, data loading patterns outside JAX, logging and monitoring, and reproducibility practices; load while building or debugging the training loop.

## Architecture Selection

- file: references/architecture_selection.md

Choosing architectures by modality — tabular, sequences and time series, images, and attention/transformers; load when deciding what kind of model to build.

## Regularisation and Overfitting

- file: references/regularisation_overfitting.md

Core regularisation techniques, data augmentation by modality, and diagnosing capacity versus overfitting problems from the train/validation loss gap; load when a model is over- or under-fitting.

## Hyperparameter Tuning

- file: references/hyperparameter_tuning.md

The highest-leverage hyperparameters and a coarse-to-fine, Optuna-driven search strategy; load once a model trains end-to-end and is ready to be tuned.

## Evaluation

- file: references/evaluation.md

Neural-specific evaluation considerations — eval-mode correctness, calibration, seed averaging, test-time augmentation, and ensembling with classical models; load when evaluating a trained model.
