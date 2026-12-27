# Machine Learning — Splitting Strategy

- The split strategy encodes assumptions about the real-world prediction setting; getting it wrong produces metrics that don't generalise — the question to ask is "what will be new when the model is used?": new rows, new entities, a later time, or a new place
- Temporal data requires time-ordered splits to avoid the model seeing the future during training — random shuffling of chronological data is a quiet but serious source of leakage; when labels take time to arrive, or features look back over a window, leave a gap between training and validation as well (`TimeSeriesSplit(gap=...)`)
- When rows share an entity (user, customer, session, location), entity-aware splits (`GroupKFold`, `StratifiedGroupKFold`) prevent the model from memorising entities it will never see again; if the model will serve known entities, a split over time within them may be the realistic one
- Stratified splits preserve class distribution across folds and are particularly important when classes are rare
- Exact and near duplicates across splits act like leaked labels; look for them before splitting, particularly in text and images
- How much data to hold out depends on the precision needed: count the positives, or the independent groups, in the validation set rather than its rows
- More folds use more of the data for training at a higher cost; repeating the split with different seeds shows how much of a score is due to the split
- Choosing a model and estimating its performance on the same folds is optimistic; nested cross-validation or an untouched test set gives the honest estimate
- The test set should be treated as a one-time evaluation; tuning against it invalidates it as an unbiased estimate
- Save the fold assignments, so that every model is compared on the same splits
- Check the result: sizes, date ranges, target rates, and no entity on both sides. A classifier that easily tells training rows from test rows shows that the two differ, and which features make them differ
