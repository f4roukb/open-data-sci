# Deep Learning — Optax: Optimisation and Schedules

Optax provides the optimiser, learning rate schedule, and gradient transformation pipeline for training JAX models.

**Optimiser selection**
- `optax.adamw` — Adam with decoupled weight decay; a common starting point for most deep learning tasks; weight decay shrinks weights directly instead of passing through the adaptive scaling, and is usually left off biases and normalisation parameters with its `mask` argument
- `optax.adam` — standard Adam; suitable when weight decay is handled separately or not needed
- `optax.sgd` — SGD with optional momentum and Nesterov acceleration; can outperform Adam on well-tuned image classification and other tasks where the loss landscape is smooth and the learning rate schedule is carefully designed
- `optax.lamb` — layer-wise adaptive moments; scales to very large batch sizes for distributed training
- `optax.lion` — evolved optimiser; uses sign-based updates and less memory than Adam; it needs a smaller learning rate and larger weight decay than AdamW
- `optax.contrib` holds newer optimisers (Muon, schedule-free variants); worth a comparison when training time dominates, with the learning rate tuned for each, since an untuned comparison favours whichever suits the default

**Learning rate schedules**
- `optax.warmup_cosine_decay_schedule` — linear warmup followed by cosine decay; widely used for transformers and reasonable elsewhere; it needs the total number of *steps* (epochs × batches), a frequent source of schedules that end too early or never decay
- `optax.cosine_decay_schedule` — cosine annealing without warmup; suitable when training is long enough that warmup is unnecessary
- `optax.linear_schedule` — linear interpolation between two values; useful for warmup phases or simple decay
- `optax.exponential_decay` — step-based exponential decay; commonly used with SGD for image classification
- `optax.piecewise_constant_schedule` — manual step-function schedule; useful when domain knowledge dictates specific rate changes at known training milestones
- Schedules are passed as the `learning_rate` argument to the optimiser; they receive the step count and return the current rate

**Gradient transformations**
- `optax.clip_by_global_norm` — clips gradients to a maximum global norm; essential for training RNNs, transformers, and any architecture prone to gradient explosion; a global norm of 1.0 is a common starting point
- `optax.chain` — composes multiple gradient transformations sequentially in order, e.g. `optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule))`; clipping belongs before the optimiser, so that it acts on the gradients
- `optax.MultiSteps(optimizer, every_k_schedule=k)` — averages gradients over `k` steps before applying them; simulates larger effective batch sizes when memory is constrained (schedules then count updates, not batches)
- `optax.incremental_update(params, average, step_size)` — keeps a moving average of the parameters, a smoothed copy often better for evaluation; `optax.ema` averages the updates instead

**Loss functions**
- `optax.softmax_cross_entropy_with_integer_labels` — classification with integer targets; numerically stable and avoids manual one-hot encoding
- `optax.softmax_cross_entropy` — classification with one-hot or soft targets
- `optax.sigmoid_binary_cross_entropy` — binary or multi-label classification
- `optax.l2_loss`, `optax.huber_loss`, `optax.squared_error` — regression losses with different outlier sensitivity profiles; `l2_loss` is half of `squared_error`
- These return one value per example: average them, over real positions only when inputs are padded

**Optimiser state management**
- `optax.inject_hyperparams` wraps an optimiser to make hyperparameters (learning rate, weight decay) accessible and modifiable in the optimiser state — useful for logging the current learning rate or implementing custom schedule logic
- `nnx.Optimizer` does the following for Flax NNX models (see the Flax reference)
- Optimiser state is a pytree that mirrors the parameter structure; it is initialised with `opt.init(params)` and updated with `opt.update(grads, opt_state, params)`, whose updates `optax.apply_updates` adds to the parameters; save it with the parameters to resume training exactly
