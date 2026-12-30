---
name: data-science
description: 'The general practice of turning a question into an analysis: framing it precisely, exploring and preparing the data, reasoning about causality, testing hypotheses rigorously, building and evaluating models, and communicating the result. The skills below cover the full arc from a vague request to a defensible finding; load the one that matches the stage of work in front of you.'
---
# Data Science Skill

The general practice of turning a question into an analysis: framing it precisely, exploring and preparing the data, reasoning about causality, testing hypotheses rigorously, building and evaluating models, and communicating the result. The skills below cover the full arc from a vague request to a defensible finding; load the one that matches the stage of work in front of you.

## Framing the Problem

- file: references/framing_the_problem.md

Grounding a vague request in a concrete hypothesis or target metric, telling descriptive, predictive and causal questions apart, defining what a "good" answer looks like, and separating exploratory from confirmatory work; load at the very start of any analysis, before touching data.

## Exploratory Analysis

- file: references/exploratory_analysis.md

Profiling shape, dtypes, missingness, and cardinality; reading distributions and correlations; finding disguised missing values, and treating time-indexed data chronologically; load once the question is framed and before any modelling or cleaning decisions are made.

## Data Quality & Preparation

- file: references/data_quality_preparation.md

Diagnosing why data is missing, investigating outliers before treating them, checking joins for row inflation or key loss, and matching encoding and scaling choices to the model; load while cleaning and preparing data for analysis or modelling.

## Causality & Confounding

- file: references/causality_confounding.md

Distinguishing correlation from causation, deciding what to adjust for (and what not to), watching for selection and survivorship bias, and what each study design asks you to believe; load whenever an analysis aims to inform a decision rather than just describe what happened.

## Granularity & Aggregation

- file: references/granularity_aggregation.md

Establishing what one row represents, making aggregation choices explicit, and avoiding double counting, averages of averages and aggregating at the wrong level; load whenever joining, comparing, or summarising datasets.

## Statistical Testing

- file: references/statistical_testing.md

Sample size and power, the right unit of analysis, choosing the right parametric or non-parametric test, correcting for multiple comparisons, reading p-values, effect sizes, and confidence intervals together, and running experiments; load whenever a claim needs to be tested rigorously.

## Modeling & Evaluation

- file: references/modeling_evaluation.md

Deciding whether the model should predict or explain, establishing a naive baseline, choosing a model family driven by problem structure, selecting metrics and split strategies that reflect the real objective, and translating performance into the decision's terms; load once the analysis moves into building and evaluating a model, and see the `machine-learning` skill for depth.

## Communicating Findings

- file: references/communicating_findings.md

Reporting estimates with uncertainty, leading with the finding before the methodology, surfacing caveats and assumptions, choosing honest charts, and being explicit when the data doesn't support a strong conclusion; load when writing up or presenting results.
