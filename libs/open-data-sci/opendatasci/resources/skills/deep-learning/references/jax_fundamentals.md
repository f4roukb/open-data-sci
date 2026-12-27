# Deep Learning — JAX Fundamentals

JAX programs are built from pure functions transformed by a small set of composable primitives. Understanding these primitives and the constraints they impose is essential before writing any model code.

**Functional purity and side effects**
- JAX transformations (`jit`, `grad`, `vmap`, `scan`) require pure functions: given the same inputs, the function must return the same outputs with no observable side effects; Python side effects (`print`, appending to a list, reading a global) run only while the function is traced, not on later calls, which silently gives wrong results; use `jax.debug.print` to print from inside
- All randomness flows through explicit PRNG keys (`jax.random.key`); splitting a key into subkeys before each stochastic operation (dropout, initialisation, data augmentation) ensures reproducibility and correct behaviour under `jit` and `vmap`
- State (model parameters, optimiser state, batch-norm statistics, RNG keys) is passed explicitly as function arguments and returned as outputs rather than mutated in place — this is the central design difference from imperative frameworks

**Core transformations**
- `jax.jit` compiles a function via XLA for fast execution; the first call traces and compiles, subsequent calls with the same input shapes and dtypes hit the cache — shape-changing inputs trigger recompilation, so pad variable-length inputs to a few fixed sizes
- Inside a transformed function, a Python `if` or `while` can't depend on an array's value (it raises an error): use `jnp.where`, `jax.lax.cond` or `jax.lax.while_loop`, or mark an argument that rarely changes as static (`static_argnums`)
- JAX returns before the computation finishes: call `.block_until_ready()` on the result when timing, and leave out the first, compiling call
- `jax.grad` computes gradients of a scalar-valued function with respect to its first argument (or specified `argnums`); for auxiliary outputs alongside the gradient, use `jax.value_and_grad` with `has_aux=True`
- `jax.vmap` vectorises a function over a batch dimension, replacing explicit loops with efficient batched operations; use it to write per-example logic and let JAX handle batching
- `jax.lax.scan` replaces Python for-loops over sequential operations (RNN steps, iterative algorithms) with a compiled loop, which compiles much faster than an unrolled one; its gradient still stores every step's intermediates, so for long sequences wrap the step in `jax.checkpoint` to trade computation for memory

**Array semantics**
- JAX arrays are immutable; "updates" produce new arrays (e.g. `x.at[i].set(v)` returns a new array rather than modifying `x`)
- Default dtype promotion in JAX follows its own rules, not NumPy's; float32 is the standard training dtype, and float64 is off unless `jax_enable_x64` is set, so a request for it gives float32 with only a warning
- JAX's NumPy API (`jax.numpy`) mirrors NumPy closely but not identically — in particular, out-of-bounds reads return the last element and out-of-bounds updates are ignored, rather than raising; `jax.debug_nans` helps find where a NaN first appears
