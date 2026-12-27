# Deep Learning — Training Loop Design

The training loop ties the model, the optimiser and the data together; the code names below are JAX's, and the PyTorch reference has its equivalent. Getting the structure right from the start prevents a class of bugs that are difficult to diagnose later.

**Standard loop structure**
- A training step function takes the model, optimiser state, a batch of data, and (when needed) an RNG key; it computes the forward pass, loss, and gradients, applies the optimiser update, and returns the updated model, updated optimiser state, and metrics — this function is the natural unit of `jit` compilation
- Use `jax.value_and_grad` with `has_aux=True` to compute the loss and gradients in a single pass while returning auxiliary outputs (per-example losses, logits, intermediate activations for logging)
- Apply `nnx.jit` (or `jax.jit`) to the training step function; this compiles it once and reuses the compiled version for every batch — ensure all inputs have static shapes to avoid recompilation
- An epoch loops over batches from the data loader, calls the compiled training step, and accumulates metrics; an outer loop iterates over epochs

**Data loading**
- JAX does not include a data loading pipeline; data preparation and batching are handled outside JAX using NumPy, Pandas, or any standard Python tooling
- Convert data to JAX arrays (`jnp.array`) at the batch level, not the dataset level — loading entire large datasets into device memory is often unnecessary and wasteful
- If the accelerator sits idle between batches, loading is the bottleneck: prepare batches ahead in background threads or processes, or move a small dataset to the device once
- For datasets that fit in memory, a simple pattern is: shuffle indices at the start of each epoch, slice into batches, and convert each batch to `jnp.array` as it is consumed
- Ensure consistent batch sizes (drop the last partial batch in training; pad and mask it in evaluation) to avoid triggering JIT recompilation on the final batch of each epoch

**Logging and monitoring**
- Track training loss, validation loss, and the primary evaluation metric per epoch at minimum; per-batch training loss reveals learning dynamics (oscillation, divergence, plateaus) that per-epoch averages can conceal
- When using a learning rate schedule, log the current learning rate alongside loss to diagnose whether decay is too aggressive or too slow
- A sudden spike in training loss often indicates a learning rate that is too high, a data loading bug (corrupted batch), or numerical instability — logging the gradient norm helps tell them apart
- Before a long run, overfit one small batch, then run a short training end to end, evaluation and checkpointing included; most bugs show up there
- Save checkpoints regularly (parameters, optimiser state, step, seed) and keep the best by validation metric, so an interrupted run can resume

**Reproducibility**
- Fix all random seeds: Python's `random.seed`, NumPy's `np.random.seed`, and the initial JAX PRNG key (`jax.random.key(seed)`)
- Deterministic data shuffling (seeded permutation of indices) ensures the same batch order across runs
- JAX's XLA compilation is deterministic given the same inputs and platform, but results may differ across hardware and library versions due to floating-point non-associativity in parallel reductions

**Experiment tracking**
- Log each training run to MLflow: hyperparameters and seed as parameters, training loss, validation loss and the primary metric per epoch as stepped metrics, and the learning-rate schedule and best checkpoint's epoch as parameters or tags; log at the epoch (or fixed-interval) cadence rather than every step, and call `mlflow.log_metric` only from host code, never inside a jitted function; install and configure MLflow as described in the `python-environment` skill when that skill is available (skip tracking if MLflow isn't importable)
