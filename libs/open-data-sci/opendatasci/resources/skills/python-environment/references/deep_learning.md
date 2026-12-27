# Python Environment — Deep Learning

These are part of the environment **only when the deep-learning option is enabled**; otherwise they cannot be installed, so say so and use scikit-learn or gradient boosting instead. GPUs they use here: an NVIDIA one on Linux (PyTorch and JAX), Apple Silicon's on macOS (PyTorch only, as device `mps`, without float64). Otherwise they run on CPU. So on a Mac, prefer PyTorch when training needs the GPU. The `deep-learning` skill covers when deep learning is the right tool and how to build, train and evaluate models with JAX, Flax and Optax.

### JAX
- When: the default framework in the `deep-learning` skill — NumPy-like arrays with `jit`, `grad` and `vmap`; also fast differentiable numerics outside deep learning
- Package: `jax` (import `jax`)
- Docs: https://docs.jax.dev/en/latest/
- Popular extras: none to add: `cuda13` (NVIDIA GPU) is already included on Linux

### Flax
- When: neural-network layers and models on JAX, through the NNX API
- Package: `flax` (import `flax.nnx`)
- Docs: https://flax.readthedocs.io/en/latest/
- Popular extras: none in common use

### Optax
- When: optimisers (AdamW, SGD with schedules), gradient clipping and losses for JAX training loops
- Package: `optax` (import `optax`)
- Docs: https://optax.readthedocs.io/en/latest/
- Popular extras: none in common use

### PyTorch
- When: when a model, checkpoint or library only exists for PyTorch (most Hugging Face models, torchvision-style code), or the user works in PyTorch
- Package: `torch` (import `torch`)
- Docs: https://docs.pytorch.org/docs/stable/
- Popular extras: none in common use (GPU builds come from PyTorch's own package index)

### Transformers
- When: pretrained text, vision and audio models from the Hugging Face Hub — fine-tuning or inference; pick the checkpoint with the `huggingface-co` skill. Public checkpoints download from the Hub (`huggingface.co` is reachable on the desktop) into a cache kept between sessions, so a model downloads once; a gated or private one needs a token the sandbox doesn't have, so ask the user to download it into the workspace
- Package: `transformers` (import `transformers`)
- Docs: https://huggingface.co/docs/transformers/index
- Popular extras: `torch` (PyTorch backend), `sentencepiece` and `tiktoken` (tokenizers), `vision`, `audio`, `accelerate` (multi-device training)

### Sentence Transformers
- When: text embeddings for semantic search, clustering, deduplication, or as features for a classical model
- Package: `sentence-transformers` (import `sentence_transformers`)
- Docs: https://sbert.net/
- Popular extras: `train` (fine-tuning), `onnx` (faster CPU inference), `image` (CLIP-style image embeddings)
