# Python Environment — Explainability

Explaining what a model learned, globally and per prediction. The `machine-learning` skill's interpretability reference covers which explanation to trust and how to present it.

### SHAP
- When: Shapley-value attributions for any model — exact and fast for tree ensembles (`TreeExplainer` for XGBoost, LightGBM, CatBoost, random forests), with summary, dependence and waterfall plots
- Package: `shap` (import `shap`)
- Docs: https://shap.readthedocs.io/en/latest/
- Popular extras: none in common use (`cuda` builds GPU tree explanations)

### InterpretML
- When: models that are interpretable by design — Explainable Boosting Machines reach gradient-boosting accuracy with exact per-feature shape functions — plus a dashboard comparing global and local explanations
- Package: `interpret` (import `interpret`) — needs approval
- Docs: https://interpret.ml/docs/
- Popular extras: none in common use
