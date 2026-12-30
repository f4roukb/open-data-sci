# Deep Learning — Architecture Selection

Architecture choice should be driven by the data modality, the nature of the prediction task, and the available data volume — not by a default preference for a familiar architecture. Whether to start from a pre-trained model usually matters more than which architecture to choose: when one exists for the modality and its licence and size fit, it is worth trying before training from scratch.

**Tabular data**
- A 2–4 layer MLP with ReLU (or GELU) activations, batch normalisation or layer normalisation, and dropout is a sensible neural baseline for tabular data, with width and depth to be tuned; results depend heavily on preprocessing (scaled or quantile-transformed inputs) and regularisation
- Learned embeddings (`nnx.Embed`) for categorical features, concatenated with normalised continuous features, often outperform one-hot or ordinal encoding for high-cardinality columns
- For tabular tasks, gradient-boosted trees are the baseline to beat; recent architectures and pre-trained tabular models match them on many datasets, and a neural model also adds diversity to an ensemble

**Sequences and time series**
- For short-to-medium sequences, 1D convolutions (`nnx.Conv` with appropriate kernel sizes) with residual connections capture local patterns efficiently and are faster to train than recurrent architectures
- GRU and LSTM cells process sequences step-by-step and naturally handle variable-length inputs; in JAX, use `nnx.RNN` or `jax.lax.scan` rather than Python for-loops
- For long sequences where global context matters, self-attention (transformer) architectures are more expressive but scale quadratically with sequence length; for very long sequences, consider windowed or linear attention, or state-space models
- For forecasting, compare with a seasonal-naive forecast and a simple linear model on past values, which are often hard to beat

**Images**
- Convolutional architectures (ResNet-style blocks using `nnx.Conv` + batch norm + residual connections) and vision transformers are both established; the former need less data when training from scratch, and depth and width scale with data volume and image resolution
- When building from scratch with limited data, prefer shallower architectures with aggressive data augmentation over deep networks that overfit
- For transfer learning scenarios, train a new head on frozen features first, then the full model with a lower learning rate for pre-trained layers if labels allow; use the input size and normalisation the model was trained with. Most checkpoints are published for PyTorch, which may decide the framework

**Attention and transformers**
- The transformer block (multi-head self-attention + feedforward + layer norm + residual connections) is the dominant architecture for sequence modelling tasks with sufficient data
- Padding needs a mask, and predicting the next step needs a causal one; a missing mask shows up as results too good to be true
- Pre-norm (layer norm before attention and feedforward) tends to train more stably than post-norm, especially for deeper models
- Positional encoding (sinusoidal, learned, or rotary) is essential — without it, the attention mechanism is permutation-invariant and cannot distinguish token order
