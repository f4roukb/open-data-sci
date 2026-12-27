# Machine Learning — Evaluation & Diagnostics

**The metric**
- Choose it from the decision: ranking quality (ROC AUC, average precision), the quality of the probabilities (log loss, Brier score), or the outcome at an operating point (precision, recall, cost) are different things, and a model can lead on one and trail on another
- For regression, MAE rewards predicting the median and RMSE the mean, so the metric changes what the model should output; errors on a log scale weigh relative differences
- Always show the baseline beside the model, and an interval or fold spread beside the score — bootstrap by entity when rows are related

**Looking past the headline**
- Aggregate metrics can hide a lot; slicing by relevant subgroups, prediction ranges, or time periods often reveals where a model underperforms in ways the headline number conceals — with small slices, check that the difference exceeds their noise
- Error analysis — directly examining mispredictions (false positives, false negatives, worst residuals, confused classes) — is often more informative than metrics alone; patterns in where a model fails point directly at what to fix, and some of the "errors" turn out to be wrong labels
- Residual analysis for regression surfaces systematic patterns — heteroscedasticity, non-linearity, outlier influence — that aggregate error metrics don't capture
- Cross-validation spread (mean ± std across folds) characterises how stable performance is, not just what the best-case number is; folds share training data, so it is a guide rather than a formal interval

**From scores to decisions**
- The decision threshold affects the precision-recall tradeoff and should be chosen deliberately based on the relative cost of false positives versus false negatives, or on how many cases can be handled, not left at a default; choose it on validation data, not on the test set (scikit-learn's `TunedThresholdClassifierCV` does so by cross-validation)
- Probability calibration matters when predicted scores are used as actual probability estimates rather than just rankings: check a reliability curve, and correct it on data not used for training (sigmoid with little data, isotonic with more)
- When a decision needs a range rather than a point, quantile models or conformal prediction give intervals; verify their coverage on held-out data, overall and by subgroup

**If something looks wrong**
- Far better than expected: suspect leakage — retrain without the strongest feature, and look at when it becomes known
- Good in validation, poor on newer data: compare feature distributions, then the relationship between features and target, over time
- Whoever will use the model needs its limits as well as its score: the population and period it was tested on, where it fails, and what to monitor once it runs
