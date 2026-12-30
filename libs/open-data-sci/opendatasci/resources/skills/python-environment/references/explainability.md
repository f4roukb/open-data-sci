# Python Environment — Explainability

Explaining what a model learned, globally and per prediction. The `machine-learning` skill's interpretability reference covers which explanation to trust and how to present it.

### SHAP
- When: Shapley-value attributions for any model — exact and fast for tree ensembles (`TreeExplainer` for XGBoost, LightGBM, CatBoost, random forests), with summary, dependence and waterfall plots. `TreeExplainer` rejects Falcata models. For boosted trees, save the model as text and load it with `lightgbm.Booster(model_file=...)`, which `TreeExplainer` accepts (except for oblivious trees, where it can return NaN), or get the same values from `booster.predict(X, pred_contrib=True)` (one column per feature, then the base value; multiclass models repeat this per class) and put them in a `shap.Explanation` for SHAP's plots. For random forests, divide them by the number of trees. For Falcata's `DiverseEnsemble`, oblique or linear trees, use the slower `shap.Explainer(model.predict, X_background)`
- Package: `shap` (import `shap`)
- Docs: https://shap.readthedocs.io/en/latest/
- Popular extras: none in common use (`cuda` builds GPU tree explanations)

### InterpretML
- When: models that are interpretable by design — Explainable Boosting Machines reach gradient-boosting accuracy with exact per-feature shape functions — plus a dashboard comparing global and local explanations
- Package: `interpret` (import `interpret`)
- Docs: https://interpret.ml/docs/
- Popular extras: none in common use
