# Deep Learning — Flax NNX: Defining Models

Flax NNX is the module API for defining neural network architectures on JAX. It provides a Pythonic, mutable-object interface that handles the functional-purity requirements of JAX under the hood.

**Module basics**
- Subclass `nnx.Module` to define layers and models; parameters are declared as `nnx.Param` (or created implicitly by built-in layers like `nnx.Linear`, `nnx.Conv`, `nnx.BatchNorm`) and become part of the module's state
- Modules are mutable Python objects during construction and outside JIT; inside `nnx.jit`-wrapped functions, Flax NNX manages the functional transformation automatically — you write imperative code and NNX lifts it to pure functions for JAX
- Submodules kept in a list must be wrapped in `nnx.List`: a plain Python list of layers raises an error in recent versions
- Use `nnx.Rngs` to manage PRNG keys for initialisation, dropout, and other stochastic layers; pass an `nnx.Rngs` object at module construction and Flax handles key splitting across layers

**Built-in layers**
- `nnx.Linear` — dense layer; the fundamental building block for MLPs and projection heads
- `nnx.Conv` — convolution; supports arbitrary dimensionality via `kernel_size` and standard options (strides, padding, dilation, feature groups)
- `nnx.BatchNorm` — batch normalisation; tracks running statistics via `nnx.BatchStat` and switches between batch and running statistics with train and eval modes
- `nnx.LayerNorm` — layer normalisation; preferred over batch norm for small batches, sequence models, and transformers
- `nnx.Dropout` — inverted dropout; active in train mode, where it needs an RNG stream, and does nothing in eval mode
- `nnx.Embed` — embedding table; maps integer indices to dense vectors, the entry point for categorical features and token-based inputs
- `nnx.MultiHeadAttention` — scaled dot-product multi-head attention
- `nnx.GRUCell`, `nnx.OptimizedLSTMCell` with `nnx.RNN` — recurrent layers, with the loop over time handled for you

**Training step**
- `nnx.Optimizer(model, tx, wrt=nnx.Param)` holds the Optax optimiser's state, and `optimizer.update(model, grads)` applies a step; older examples omit `wrt` and the `model` argument, and fail on current versions

```python
@nnx.jit
def train_step(model, optimizer, x, y):
    def loss_fn(model):
        return optax.squared_error(model(x), y).mean()

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)  # model and optimizer are updated in place
    return loss
```

**State management**
- `nnx.state(model, nnx.Param)` extracts all trainable parameters as a nested pytree; `nnx.state(model, nnx.BatchStat)` extracts batch statistics — this separation enables clean update logic where only parameters receive gradients
- `graphdef, state = nnx.split(model)` separates structure from values, and `nnx.merge(graphdef, state)` rebuilds the model; `state` is what to save (Orbax is the usual library), together with the code and settings that build the model
- When composing models from submodules, parameter namespacing follows the attribute hierarchy automatically

**Train/eval mode**
- Modules that behave differently during training versus inference (dropout, batch norm) follow the mode set by `model.train()` and `model.eval()`, or flags passed to the call (`deterministic`, `use_running_average`) — always ensure the correct mode is active before each forward pass; two evaluations of the same input that differ mean it isn't
