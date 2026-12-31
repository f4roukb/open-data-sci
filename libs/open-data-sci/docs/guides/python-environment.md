# Python environment

On the desktop, the agent's code runs in a Python environment of its own. It has the usual data science libraries, and your own environment is never touched.

It is at `~/.opendatasci/pyenvs/default`, and every workspace on the machine shares it. Code in the sandbox can use it but not change it.

## Build it

The environment must be built once per machine, before the agent runs code:

```python
from opendatasci import OpenDataSciConfig
from opendatasci.python_env.desktop import create_desktop_python_env


async def build() -> None:
    config = OpenDataSciConfig()
    python_env = create_desktop_python_env(
        deep_learning=config.desktop.deep_learning,
        operating_system=config.operating_system,
    )
    await python_env.ensure(on_output=print)
```

`ensure` returns at once if the environment is already there, so you can call it whenever your program starts. Without it, running code raises `PythonEnvSetupError`.

To start again from scratch, delete the folder and build it again.

## What it has

| For | Libraries |
|---|---|
| Data | pandas, polars, DuckDB, NumPy, and readers for Excel, Parquet and XML |
| Statistics and machine learning | scikit-learn, statsmodels, SciPy |
| Charts | matplotlib, seaborn, plotly |

The versions are fixed by each release of OpenDataSci.

## Other packages

The agent installs what it needs from PyPI, with its `install_from_pypi` tool:

- **Popular packages** install without asking: XGBoost, LightGBM, Optuna, SHAP, Prophet, GeoPandas, Streamlit and others. `trusted_packages` has the full list.
- **Any other package** needs your [approval](questions-and-approvals.md). The request names the exact version, and its known serious vulnerabilities.

Only prebuilt packages (wheels) are accepted, by name and version: no URLs, no paths, no source builds. The libraries that the environment came with keep their versions, unless the agent asks for another version of one.

A package stays installed, for every workspace.

## Deep learning

PyTorch, JAX, Flax, Transformers and Sentence Transformers are not included by default, as they take several gigabytes. Turn them on with `OPENDATASCI_DEEP_LEARNING=true`, or in code:

```python
from opendatasci import OpenDataSciConfig
from opendatasci.configs import DesktopConfig

config = OpenDataSciConfig(desktop=DesktopConfig(deep_learning=True))
```

Do it before you build the environment, to have them from the start. In an environment that exists, the agent installs them when it needs them.

They need Linux, Windows, or macOS 14 or later on Apple Silicon.

### GPUs

| | PyTorch | JAX |
|---|---|---|
| Linux and WSL2, NVIDIA | GPU | GPU |
| macOS, Apple Silicon | GPU | CPU |
| Windows | CPU | CPU |

On Windows, use WSL2 for an NVIDIA GPU. See also [what GPU access exposes](sandbox-limits.md#gpu-access).

### NPUs

NPUs run trained models, but don't train them. The agent can export a model to ONNX, then run it on Apple's Neural Engine, or on an Intel NPU on Linux and Windows with [Intel's driver](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-npu.html). This has not been tested on a real NPU yet.

## Use another environment

An [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself) takes a `python_env`. Give the same one to its sandbox factory: the agent installs packages into it, and the sandbox runs code with it.

```python
from opendatasci import OpenDataSciConfig
from opendatasci.python_env.desktop import create_desktop_python_env
from opendatasci.sandbox.desktop import DesktopSandboxFactory

config = OpenDataSciConfig()
python_env = create_desktop_python_env(
    deep_learning=False, operating_system=config.operating_system
)
sandbox_factory = DesktopSandboxFactory(
    python_env=python_env, operating_system=config.operating_system
)
```

- **A separate environment:** pass `root` to `create_desktop_python_env`, with a folder outside every workspace.
- **Another kind**, such as conda: implement `BasePythonEnv`. To keep the approval rules above, use `untrusted_requirements` in it.
- **None:** code runs with your program's own interpreter, and the agent can't install packages. Sandboxes in the cloud bring their own.

## Reference

::: opendatasci.python_env.desktop.create_desktop_python_env

::: opendatasci.python_env.BasePythonEnv

::: opendatasci.python_env.desktop.DesktopPythonEnv
    options:
      members: false

::: opendatasci.python_env.trusted_packages

::: opendatasci.python_env.untrusted_requirements

::: opendatasci.python_env.PythonEnvSetupError

::: opendatasci.python_env.UntrustedRequirementError
