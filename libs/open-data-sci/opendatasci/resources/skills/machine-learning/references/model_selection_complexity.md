# Machine Learning — Model Selection & Complexity

**Principles**
- A minimal baseline establishes the floor: what performance is achievable with no model at all, or with a trivial rule? This makes the value of subsequent complexity concrete and measurable
- Increasing model complexity should be driven by measured improvement on held-out data, not by a prior assumption that a more powerful model will help — underfitting is a real failure mode too
- Model selection should follow the problem structure and data characteristics, not a habitual preference for any particular algorithm family — the choice of model is itself a design decision that deserves the same rigour as any other modelling choice
- The right level of complexity depends on data volume, feature richness, signal-to-noise ratio, and interpretability requirements; many real problems are solved well by simple models, and complexity beyond what the signal supports hurts rather than helps
- Constraints beyond the score narrow the field early: latency, memory, retraining cost, explanation requirements, licences, and who will maintain it

**What each family assumes**
- Linear models assume additive, globally linear effects and are easy to interpret, debug, and regularise; they extrapolate, for better or worse, and hold up well with few rows or many sparse features
- Tree-based ensembles capture interactions and non-linearities without explicit feature engineering and are relatively robust to irrelevant features and scale differences; they can't predict beyond the range of the training target, which matters for trends
- Neural networks learn representations end-to-end and combine modalities, but usually ask for more data, tuning effort and iteration than the alternatives
- Nearest neighbours, support vector machines and Gaussian processes remain good options on small data, the last with uncertainty included; their cost grows quickly with rows

**Starting points by modality** — to be tested against each other, not assumed
- Tabular: regularised linear models, random forests and gradient boosting (LightGBM, XGBoost, CatBoost, Falcata on an NVIDIA GPU, scikit-learn's `HistGradientBoosting`) cover most needs; recent neural architectures and pre-trained tabular models are now competitive, particularly on small to medium tables, where they can be installed and their licence allows it
- Text: TF-IDF with a linear classifier is a strong, cheap baseline; embeddings from a pre-trained model with a simple classifier need little training; a fine-tuned encoder raises the ceiling at a higher cost; a prompted language model suits tasks with few labels
- Time series: seasonal-naive and statistical methods (ETS, ARIMA, Theta) are often sufficient when series are short or few; models with lagged features add value with many related series or informative outside signals; pre-trained forecasters can be tried without training
- Images: features from a pre-trained backbone with a simple classifier are quick; fine-tuning the backbone usually does better when labels allow
- Current rankings change yearly: when the choice matters, look up a recent benchmark for the modality and data size rather than relying on memory

**Comparing**
- Compare candidates on the same folds with comparable tuning effort; an untuned competitor makes any favourite look good
- Judge the difference fold by fold: a gain smaller than its variation between folds or seeds is not a reason to choose the more complex model
- Ensembling helps most when the members make different mistakes — different families, features or data samples; close relatives (e.g., XGBoost, LightGBM, CatBoost, Falcata) agree more, so expect a smaller gain, and weigh it against the cost of running several models
- Log the baseline and each candidate model as separate MLflow runs under one experiment (model class, hyperparameters, feature set, CV scheme, metric mean and standard deviation) so the case for escalating complexity rests on recorded comparisons; setup is in the `python-environment` skill when that skill is available (skip tracking if MLflow isn't importable)
