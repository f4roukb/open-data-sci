# Deep Learning — Library Stack

**Key documentation references:**
- JAX fundamentals (jit, grad, vmap, scan): https://docs.jax.dev/en/latest/
- Flax NNX (modules, state, lifting): https://flax.readthedocs.io/en/latest/nnx_basics.html
- Optax (optimisers, schedules, losses): https://optax.readthedocs.io/en/latest/

**On a Mac**, JAX runs on CPU only; PyTorch can use the Apple Silicon GPU (`mps`). Prefer PyTorch there for training that is slow on CPU.
