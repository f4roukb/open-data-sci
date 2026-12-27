# Machine Learning — Interpretability

- Start from who needs the explanation and why — debugging, trust, regulation, or advice to act on — since each needs a different one
- Understanding what a model has learned is distinct from understanding the world: explanations describe the model's behaviour, not causes, and explaining a poor model explains nothing
- Global importances summarise the model's overall behaviour across the dataset; local explanations explain individual predictions — both are useful but answer different questions
- Impurity-based importance measures are known to favour high-cardinality features and are computed on training data; permutation importance on held-out data and SHAP values are generally more reliable, and answer "what does the score depend on" and "what moved this prediction" respectively
- Correlated features confuse all of them: importance is shared or shifted between substitutes, and permuting one creates impossible combinations; grouping related features, or retraining without them, gives a clearer answer
- Partial dependence shows an average effect and can hide opposite effects in subgroups; individual curves (ICE) or accumulated local effects reveal or avoid that
- Coefficients are comparable only when features are on a common scale, and unstable when features are collinear
- Check an explanation as you would a result: does it agree across seeds, folds and methods, and does it survive the removal of the feature it credits?
- Interpretability requirements should inform model choice early; a sparse linear model, a small tree, or an additive model such as an Explainable Boosting Machine is sometimes as accurate as a black box, whose post-hoc approximations have their own failure modes
- When explaining a prediction to the person it affects, say which factors mattered and what could change, and avoid implying that changing a feature would change the real outcome
