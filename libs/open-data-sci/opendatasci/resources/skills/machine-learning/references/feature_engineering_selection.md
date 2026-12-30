# Machine Learning — Feature Engineering & Selection

**Building features**
- The best features usually come from understanding what drives the target; asking what an expert would look at is a better start than generating every possible transformation
- For tabular data, useful transformations include datetime decomposition, lag and rolling features, ratios and differences, aggregates over related rows, and outlier treatment — the right choices are domain-dependent
- Match them to the model: trees already find thresholds and interactions but not ratios or aggregates across rows; linear models need interactions, curvature and scaling made explicit; neural networks need scaled inputs
- High-cardinality categoricals benefit from encoding strategies that don't naively explode dimensionality; the right approach (native categorical support, target or frequency encoding, hashing, embeddings) depends on the model family and available data volume
- Encodings that use the target must be computed out of fold: scikit-learn's `TargetEncoder` does so in `fit_transform`, while `fit` followed by `transform` on the same rows leaks
- Feature magnitude matters for some model families and is irrelevant for others — scaling decisions should match the model's sensitivity
- Text and images can enter a tabular model as embeddings from a pre-trained model

**Keeping them honest**
- Preprocessing transformations need to be fit only on training data and applied consistently to every split; fitting on the full dataset before splitting leaks distributional information into evaluation — a `Pipeline` with a `ColumnTransformer`, cross-validated as a whole, does this by construction
- For every aggregate over time, use only events before the prediction time, not the whole history of the entity
- Decide how unseen categories and newly missing values are handled before they appear
- Training/inference skew — features computed differently at training time versus inference time — is a common source of silent degradation; sharing one function between the two is the simplest protection

**Selecting**
- More features is not always better: irrelevant or redundant features add noise and variance, can hurt distance-based models, and make models harder to interpret, run and debug
- Selection is part of training: choosing features on all the data and then cross-validating gives inflated scores, even on pure noise
- Add or remove features in groups, on the same folds, and compare the change with the spread between folds; adding a random column shows what importance chance alone produces
- An identifier, or a feature that is suspiciously strong alone, deserves an explanation before it is kept
