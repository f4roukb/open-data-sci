# Deep Learning — Regularisation and Overfitting

Validation performance is the goal, and its gap with training performance a clue: large networks often fit the training data completely and still generalise. The right regularisation strategy depends on the architecture, data volume, and the specific manifestation of the overfit. More, or better, data and a pre-trained starting point usually help more than any technique below.

**Core regularisation techniques**
- Dropout (`nnx.Dropout`) randomly zeros activations during training, forcing the network to learn redundant representations; typical rates range from 0.1 to 0.5, with higher rates for larger models or smaller datasets; remember to disable dropout at evaluation time (`deterministic=True`)
- Weight decay (via `optax.adamw` or explicit L2 penalty) penalises large weights and acts as a smoothness prior; values between 1e-4 and 1e-1 are typical, with larger values for models that overfit aggressively
- Early stopping — monitoring validation loss and stopping training when it stops improving — is simple and widely effective; keep the best checkpoint rather than the last, and patience (number of epochs without improvement before stopping) should be large enough to survive temporary plateaus
- Batch normalisation has a mild regularising effect, since batch statistics vary per mini-batch, which fades with larger batches; layer normalisation has no such noise, and serves to stabilise training
- Label smoothing (replacing hard 0/1 targets with soft targets like 0.05/0.95) prevents the model from becoming overconfident and often improves calibration, particularly for classification with noisy labels

**Data augmentation**
- For images: random crops, horizontal flips, colour jitter, cutout, and mixup are the usual vocabulary; keep only those that preserve the label (a flipped digit or a recoloured lesion may not), look at a few augmented examples, and implement as NumPy/JAX transformations applied per batch during data loading
- For tabular data: noise injection (Gaussian noise on continuous features), feature masking (randomly zeroing features), and mixup between training examples can regularise when data is scarce
- For sequences: random masking, token dropping, time warping, and window cropping depending on the modality

**Diagnosing capacity problems**
- First check that the model can overfit a handful of examples, reaching a loss near zero: if it can't, the cause is a bug (labels, loss, masks, learning rate), not capacity
- When training loss is high and does not decrease: the data preprocessing has a bug, the learning rate is too low or too high, or the model lacks capacity — check them in that order
- When training loss is low but validation loss is high: overfitting — apply or increase regularisation, add data augmentation, or reduce model capacity
- When validation loss rises while accuracy still improves: the model is becoming overconfident; choose the checkpoint by the metric that matters and consider calibration
- When validation is better than training: often dropout or augmentation active only in training, or duplicates shared between the two
- When both losses plateau at a mediocre level: the feature representation may be insufficient, the architecture may be mismatched to the data structure, or the learning rate schedule may need adjustment
- Learning curves (validation performance as a function of training set size) distinguish data-limited regimes from model-limited regimes and guide whether to invest in more data or more architecture
