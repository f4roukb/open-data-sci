# Python Environment — Deep Learning

These are part of the environment **only when the deep-learning option is enabled**; otherwise they cannot be installed, so say so and use scikit-learn or gradient boosting instead. GPUs they use here: an NVIDIA one on Linux (PyTorch and JAX), Apple Silicon's on macOS (PyTorch only, as device `mps`, without float64). Otherwise they run on CPU. So on a Mac, prefer PyTorch when training needs the GPU. None of them uses an NPU: ONNX Runtime (Macs) and OpenVINO (Intel) run trained models on one. These two, `onnx` and `onnxscript` are installed on demand with `install_from_pypi`. The `deep-learning` skill covers when deep learning is the right tool, choosing the framework, how to build, train and evaluate models, and running them on an NPU.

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

### ONNX Runtime
- When: running a trained model on a Mac's Neural Engine, through Core ML, or faster on the CPU; on other systems this package uses the CPU only
- Package: `onnxruntime` (import `onnxruntime`) — installed on demand
- Docs: https://onnxruntime.ai/docs/
- Popular extras: none in common use

### OpenVINO
- When: running a trained model on an Intel NPU, which needs Intel's driver on the machine, or faster on an Intel CPU; reads ONNX files
- Package: `openvino` (import `openvino`) — installed on demand
- Docs: https://docs.openvino.ai/
- Popular extras: none in common use

### ONNX
- When: exporting a PyTorch model with `torch.onnx.export`, which needs it and ONNX Script, or inspecting an ONNX file
- Package: `onnx` (import `onnx`) — installed on demand
- Docs: https://onnx.ai/onnx/
- Popular extras: none in common use

### ONNX Script
- When: needed by `torch.onnx.export`; install it along with `onnx`
- Package: `onnxscript` (import `onnxscript`) — installed on demand
- Docs: https://microsoft.github.io/onnxscript/
- Popular extras: none in common use

### torchvision
- When: image datasets, transforms and pretrained vision models for PyTorch
- Package: `torchvision` (import `torchvision`) — installed on demand
- Docs: https://docs.pytorch.org/vision/stable/index.html
- Popular extras: none in common use

### torchaudio
- When: audio transforms and features for PyTorch
- Package: `torchaudio` (import `torchaudio`) — installed on demand
- Docs: https://docs.pytorch.org/audio/stable/index.html
- Popular extras: none

### timm
- When: the widest choice of pretrained image backbones, to fine-tune or use as feature extractors
- Package: `timm` (import `timm`) — installed on demand
- Docs: https://huggingface.co/docs/timm/index
- Popular extras: none

### Lightning
- When: PyTorch training without writing the loop: checkpoints, early stopping, mixed precision
- Package: `lightning` (import `lightning`) — installed on demand
- Docs: https://lightning.ai/docs/pytorch/stable/
- Popular extras: `extra`

### TorchMetrics
- When: metrics accumulated correctly over batches in PyTorch
- Package: `torchmetrics` (import `torchmetrics`) — installed on demand
- Docs: https://lightning.ai/docs/torchmetrics/stable/
- Popular extras: `detection`, `image`, `text`

### Accelerate
- When: needed by Transformers' `Trainer` and `device_map`; mixed precision and several GPUs in a PyTorch loop
- Package: `accelerate` (import `accelerate`) — installed on demand
- Docs: https://huggingface.co/docs/accelerate/index
- Popular extras: none in common use

### PEFT
- When: fine-tuning a large pretrained model on a small GPU, with LoRA adapters
- Package: `peft` (import `peft`) — installed on demand
- Docs: https://huggingface.co/docs/peft/index
- Popular extras: none

### Diffusers
- When: generating or editing images with pretrained diffusion models
- Package: `diffusers` (import `diffusers`) — installed on demand
- Docs: https://huggingface.co/docs/diffusers/index
- Popular extras: `torch`

### PyTorch Geometric
- When: neural networks on graphs
- Package: `torch-geometric` (import `torch_geometric`) — installed on demand
- Docs: https://pytorch-geometric.readthedocs.io/en/latest/
- Popular extras: none in common use

### Keras
- When: high-level model building, when the user works in Keras; set `KERAS_BACKEND` to `jax` or `torch` before importing it to use a backend already installed
- Package: `keras` (import `keras`) — installed on demand
- Docs: https://keras.io/
- Popular extras: none in common use

### TensorFlow
- When: only when the user's code or model needs it; it runs on the CPU here
- Package: `tensorflow` (import `tensorflow`) — installed on demand
- Docs: https://www.tensorflow.org/api_docs/python/tf
- Popular extras: none: `and-cuda` conflicts with the GPU libraries of the other frameworks

### BERTopic
- When: topics in a collection of short texts, from embeddings; more coherent than LDA
- Package: `bertopic` (import `bertopic`) — installed on demand
- Docs: https://maartengr.github.io/BERTopic/index.html
- Popular extras: none in common use

### NeuralForecast
- When: neural forecasting (N-HiTS, TFT and others) of many related series
- Package: `neuralforecast` (import `neuralforecast`) — installed on demand
- Docs: https://nixtlaverse.nixtla.io/neuralforecast/docs/getting-started/introduction.html
- Popular extras: none in common use

### EasyOCR
- When: reading text in images and scans, in over 80 languages
- Package: `easyocr` (import `easyocr`) — installed on demand
- Docs: https://github.com/JaidedAI/EasyOCR
- Popular extras: none
