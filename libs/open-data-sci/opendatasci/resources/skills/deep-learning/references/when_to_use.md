# Deep Learning — When to Use Deep Learning

Deep learning is the right choice when:
- The data has spatial, sequential, or relational structure (images, text, audio, time series, graphs) that classical models cannot capture without extensive manual feature engineering
- Data volume is large enough that representation learning outperforms hand-crafted features — training from scratch needs far more examples than fine-tuning, so plot performance against training size rather than relying on a fixed threshold
- Transfer learning from a pre-trained checkpoint is available for the domain, substantially reducing the data and compute needed to reach strong performance
- Tabular data warrants a neural approach after simpler baselines have been tried and plateaued, or when learned embeddings for high-cardinality categoricals carry signal that encoding schemes miss

There are steps between classical models and training a network: features from a frozen pre-trained model with a simple classifier often come close to fine-tuning at a fraction of the cost, and need few labels.

Before committing, check the budget: how long one training run takes on this machine (time a few batches), how many runs the work needs, and how the model will be served.

Prefer scikit-learn or gradient boosting (Falcata first; LightGBM where Falcata has no wheel) over deep learning when data is tabular and moderate in size, when interpretability and iteration speed matter more than squeezing out the last percentage point, or when the data volume is too small to support the capacity of a neural model without severe overfitting. A large table and an NVIDIA GPU are not by themselves a reason to go neural: Falcata trains gradient-boosted trees on the GPU with LightGBM's API (see the `python-environment` skill, when available).
