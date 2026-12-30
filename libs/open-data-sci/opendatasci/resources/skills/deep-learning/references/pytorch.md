# Deep Learning — PyTorch

Training with PyTorch, the framework to use on a Mac's GPU, and wherever a model or library exists only for PyTorch. The other references' advice on architecture, regularisation, tuning, evaluation and experiment tracking applies unchanged; only the code differs from JAX.

**Device**
- Pick the device once and move the model and each batch to it:

```python
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
```

- State which device a training run used; on the CPU, shrink the model, the data or the search before starting a long run
- Move data batch by batch (`x.to(device)`), not the whole dataset, unless it is small

**Training loop**

```python
model = model.to(device)  # before creating the optimiser
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
for epoch in range(epochs):
    model.train()
    total = torch.zeros((), device=device)
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.detach()
    train_loss = total.item() / len(train_loader)

    model.eval()
    with torch.inference_mode():
        ...  # validation loss and metrics
```

- `loss_fn` takes raw outputs: `CrossEntropyLoss` and `BCEWithLogitsLoss` apply the softmax or sigmoid themselves
- Avoid `.item()`, `.cpu()` and printing on every batch: each one waits for the GPU
- Save the best epoch's `model.state_dict()` and load it with `map_location=device`, so a checkpoint made on one machine opens on another
- Seed with `torch.manual_seed(seed)` and a seeded `DataLoader` generator; results still differ slightly between devices

**On a Mac (`mps`)**
- There is no float64: convert data from NumPy and pandas, which default to it, with `torch.as_tensor(array, dtype=torch.float32)` before moving it
- When an operation isn't implemented on `mps`, set `PYTORCH_ENABLE_MPS_FALLBACK=1` in the environment before Python starts (`PYTORCH_ENABLE_MPS_FALLBACK=1 python3 train.py`) to run just that one on the CPU; if it is in the inner loop, replace it, since each fallback copies data back and forth
- Memory is shared with the rest of the system: on an out-of-memory error, reduce the batch size rather than lifting the memory limit
- Small models can be faster on the CPU: time a few batches on both before a long run
- If a loss is NaN or looks wrong only on `mps`, run the same batch on the CPU to tell a bug in the model from one in the backend
