# Machine Learning — Overfitting & Regularisation

- Validation performance is what matters; the gap between training and validation helps explain it — a large gap points to variance, poor performance on both to bias — but a gap alone isn't a fault: some models fit the training data almost perfectly and still generalise best
- Before treating a gap as overfitting, rule out a validation set that differs from training (time, population) and leakage that inflates the training score; regularisation fixes neither
- Overfitting risk increases with model capacity relative to data volume, and with label noise; more data or more regularisation both reduce it
- The right form of regularisation depends on the model family: penalties on coefficients (L1, L2) for linear models; depth, leaf size, subsampling, learning rate and early stopping for boosted trees; weight decay, dropout, augmentation and early stopping for neural networks
- Learning curves (performance as a function of training set size) are a useful diagnostic: if validation performance is still rising as data is added, more data should help; if training and validation have met at a poor level, a richer model or better features are needed, not more rows
- Underfitting — where even training performance is poor — may also come from too much regularisation, too little training, or a mistake in the data; check that the model can fit a tiny sample before enlarging it
- Overfitting also happens outside the model: every feature, threshold and configuration chosen on the validation data fits it a little, and only untouched data reveals by how much
- Simplifying the inputs (fewer features, merged rare categories, constraints known to be true, such as monotonic effects) regularises too, and leaves a model that is easier to explain
