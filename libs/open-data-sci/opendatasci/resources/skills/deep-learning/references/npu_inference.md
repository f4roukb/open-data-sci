# Deep Learning — Running a Trained Model on an NPU

An NPU (Apple's Neural Engine, Intel's AI Boost) runs trained models with little power. It does not train them, and neither PyTorch nor JAX can use it directly: export the model to ONNX, then run it with a library that can.

| Machine | Library | Name of the NPU |
|---|---|---|
| Mac with Apple Silicon | `onnxruntime` | `CoreMLExecutionProvider` |
| Linux or Windows with an Intel NPU and its driver | `openvino` | `NPU` |

Other NPUs (AMD, Qualcomm) need vendor software that can't be installed here.

**When it is worth it**
- Scoring many inputs with a trained or pretrained neural network, when the GPU is absent, slow or busy; for training, use the GPU
- Not for scikit-learn or gradient-boosting models, which run on the CPU
- An NPU is not always the fastest: time it against the CPU and the GPU, leaving out the first run, which compiles the model

**Export from PyTorch**, with `onnx` and `onnxscript` installed. NPUs want fixed input shapes, so export with the batch size you will score with, and pad the last batch:

```python
model = model.cpu().eval()
example = torch.zeros(32, n_features)  # one full batch
torch.onnx.export(model, (example,), "model.onnx", input_names=["input"], dynamo=True)
```

This may also write `model.onnx.data`, the weights: keep the two files together. Some Hugging Face repositories already hold an ONNX file, often in an `onnx/` folder.

**On a Mac**

```python
import tempfile
import onnxruntime as ort

assert "CoreMLExecutionProvider" in ort.get_available_providers()
options = {
    "ModelFormat": "MLProgram",
    "MLComputeUnits": "CPUAndNeuralEngine",
    "RequireStaticInputShapes": "1",
    "ModelCacheDirectory": tempfile.mkdtemp(),
}
session = ort.InferenceSession(
    "model.onnx", providers=[("CoreMLExecutionProvider", options), "CPUExecutionProvider"]
)
outputs = session.run(None, {"input": batch})  # batch: a float32 NumPy array
```

**With an Intel NPU**

```python
import openvino as ov

core = ov.Core()
device = "NPU" if "NPU" in core.available_devices else "CPU"
compiled = core.compile_model("model.onnx", device)
outputs = compiled(batch)[0]
```

**Check before relying on it**
- Compare outputs with the original model's on a real batch: NPUs compute in 16 bits, so expect small differences, and confirm the metric you report doesn't change
- Operations the NPU can't run go to the CPU silently. On a Mac, add `"ProfileComputePlan": "1"` to the options to log which hardware runs each one; listing the provider doesn't prove the Neural Engine is used
- If the NPU is missing or fails, use the GPU or CPU and say so
