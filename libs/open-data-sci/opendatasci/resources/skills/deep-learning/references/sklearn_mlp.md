# Deep Learning — scikit-learn MLP

Use `MLPClassifier` / `MLPRegressor` when:
- The task is classification or regression on tabular features and a shallow network (1–3 hidden layers, hundreds of units) is plausible given data size
- You need sklearn pipeline compatibility (transformers, cross-validation, grid search) and the overhead of a deep learning framework is not justified
- The data fits in memory and training on the CPU is fast enough; it has no GPU support, dropout, or embeddings
- You want a quick neural-network baseline without leaving the sklearn ecosystem

Scale the inputs (and a regression target) inside the pipeline, since unscaled features are the usual reason it performs badly, and compare a few seeds, which can differ noticeably on small data. The main settings to search are `hidden_layer_sizes`, `alpha` (L2 penalty) and `learning_rate_init`. Monitor training loss via `loss_curve_` after fitting. Use early stopping (`early_stopping=True`) with a validation fraction to avoid overfitting. For anything beyond shallow feedforward networks — convolutional layers, recurrent layers, attention, custom loss functions, fine-grained training control — use a deep learning framework instead.
