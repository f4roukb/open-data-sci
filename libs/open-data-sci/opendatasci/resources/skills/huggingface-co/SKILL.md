---
name: huggingface-co
description: Curated entry points into huggingface.co — its models, datasets and leaderboards shift often enough that general knowledge goes stale fast. Load a reference here when picking a model or a dataset rather than relying on trained-in knowledge of what was state of the art.
metadata:
  app-modes: desktop
---
# huggingface.co Skill

Curated entry points into huggingface.co — its models, datasets and leaderboards shift often enough that general knowledge goes stale fast. Load a reference here when picking a model or a dataset rather than relying on trained-in knowledge of what was state of the art.

The Hub's API answers in JSON without an account: read it with `fetch_url`. Code can reach huggingface.co too, so libraries such as `transformers` download public models by themselves.

## Leaderboards

- file: references/leaderboards.md

How to find the current leaderboard for a category of model, check that it is still maintained, and read it with size, licence, language and benchmark contamination in mind; load when comparing models by published scores.

## Finding and Vetting a Model

- file: references/choosing_models.md

How to search for models, what to read in a model's card and files, licences, gated and unsafe files, and estimating whether it fits the machine; load before downloading or recommending a model.

## Finding and Using a Dataset

- file: references/datasets.md

How to search for datasets, preview rows and statistics without downloading, read them as Parquet, and judge their quality; load when looking for data on the Hub.
