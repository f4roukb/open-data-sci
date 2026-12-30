# Machine Learning — Class Imbalance

- Class imbalance affects both what the model learns and how performance is measured; addressing only one side gives a misleading picture
- Imbalance itself is often not the problem: too few positive examples, overlapping classes, or a default threshold of 0.5 usually are; count the positives before anything else, since they limit what can be learned and measured
- Accuracy, and to a lesser degree ROC AUC, can look excellent while the minority class is handled badly; precision, recall and average precision show it, with the caveat that precision depends on the prevalence in the evaluation data
- Starting with the plain model, scored on its probabilities, and choosing the threshold for the decision is a baseline that more elaborate remedies often fail to beat
- Class weighting and resampling shift the predicted probabilities away from the real rates; recalibrate on data with the original class mix if the probabilities are used
- Resampling techniques change the training distribution and should only ever be applied within the training fold — contaminating validation or test data with synthetic samples invalidates evaluation (imbalanced-learn's own `Pipeline` handles this)
- Undersampling the majority class is a practical way to cut training cost on large data; synthetic oversampling interpolates between examples, which makes little sense for categorical features or overlapping classes, so test whether it helps
- Which remedy helps depends on the dataset, so compare them, and the plain model, on untouched validation rows. LightGBM and XGBoost have class weights built in, and imbalanced-learn resamples for any model; with an NVIDIA GPU, Falcata's `DiverseEnsemble` can compare weights, focal loss and resampling in one run (see the `python-environment` skill, when available)
- Stratify the folds, and check that each contains enough positives for its score to mean something; report intervals
- Extreme imbalance changes the problem framing: precision among the top cases that can be reviewed, recall at a fixed alert rate, or anomaly detection when positives are few or keep changing, may be more appropriate than standard classification evaluation
- More positive examples, from a longer period, targeted labelling or a related label, usually help more than any technique applied to the few available
