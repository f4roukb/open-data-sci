# Data Science — Modeling & Evaluation

What a model needs to serve an analysis. The `machine-learning` skill goes deeper into each step.

- Deciding first whether the model is there to *predict* or to *explain* settles most later choices: prediction is judged on unseen data and tolerates opaque features; explanation is judged on its assumptions, needs interpretable terms, and isn't validated by accuracy alone
- A naive baseline (mean/mode predictor, last-value carry-forward, a simple rule) makes the value of a model concrete — sometimes the baseline is surprisingly hard to beat, which is itself informative
- Model choice should be driven by the problem structure, not by a default preference for a particular algorithm: consider the full spectrum from linear models (interpretable, well-regularised) through tree-based ensembles (robust to feature scale, capture interactions) to neural networks (high capacity, need volume and tuning) — the right family depends on signal strength, data volume, interpretability needs, and the nature of the decision boundary or regression surface
- For regression used to explain, look at residuals, influential points and collinearity before reading coefficients, and use robust or clustered standard errors when the errors aren't constant or independent
- Metric choice should reflect the real objective and data distribution; accuracy misleads on imbalanced problems, RMSE penalises large errors disproportionately, percentage-based errors behave badly near zero — each metric embeds assumptions worth making explicit
- Split strategy encodes assumptions about how the model will be used: stratified splits for class balance, time-ordered splits when temporal structure exists, group-aware splits when rows share an entity; the wrong strategy produces optimistic numbers that don't hold
- Evaluating on a single held-out set can be noisy; cross-validation spread gives a better picture of how stable performance is across different data slices
- Slicing metrics by relevant subgroups or prediction ranges often reveals where a model underperforms in ways aggregate numbers conceal
- When combining multiple models, diversity of predictions is what drives gains — similar models tend to make the same mistakes, so models from different families, or trained on different features, usually add more; whether the gain is worth a system that is harder to explain and maintain depends on the use
- A result much better than expected is more often leakage than success; trace the strongest features to when they become known before celebrating
- Translate performance into the terms of the decision (cases caught, money saved, hours of review) at the operating point that would actually be used
