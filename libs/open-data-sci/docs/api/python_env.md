# Python Environment

On the desktop, the agent's code runs in a Python environment of its own rather than the host interpreter: a `uv` virtual environment at `~/.opendatasci/pyenvs/default`, built once with the core data science stack (pinned in lock files shipped with the package, so setup never has to resolve versions), shared by every workspace on the machine, and outside every workspace so sandboxed code can read it but not alter it. The agent adds packages to it with its `install_from_pypi` tool, which accepts only plain PyPI requirements, installed as prebuilt wheels: at once for the packages on a trusted list, and with the user's approval for any other. The `python-environment` skill tells the agent about each library.

The environment is built only by an explicit setup, never in the middle of a run: the TUI does it on first launch behind a progress bar, and scripts call `await python_env.ensure()` once. Running code or installing a package before that raises `PythonEnvSetupError`. `create_desktop_agent()` wires an environment in for you on the desktop; with `Agent` directly, pass one to both the agent (for the install tool) and the sandbox factory (to run code with its interpreter):

```python
from opendatasci import Agent, OpenDataSciConfig
from opendatasci.python_env.desktop import create_desktop_python_env
from opendatasci.sandbox.desktop import DesktopSandboxFactory

config = OpenDataSciConfig()
python_env = create_desktop_python_env(
    deep_learning=False, operating_system=config.operating_system
)
await python_env.ensure()  # one-time download; the TUI does this on first launch
async with Agent(
    workspace=workspace,
    python_env=python_env,
    sandbox_factory=DesktopSandboxFactory(
        python_env=python_env, operating_system=config.operating_system
    ),
    config=config,
    # ...and the other dependencies, as in Agent
) as agent:
    ...
```

Without an environment, code runs with the host's own interpreter, which does not have the data science libraries, and the agent cannot install packages. Cloud sandboxes bring their own interpreter and take no environment.

To use another kind of environment (conda, a container image, ...), implement `BasePythonEnv`.

## Deep learning

The deep-learning stack (PyTorch, JAX, Flax, Transformers, Sentence-Transformers) is off by default because it adds several gigabytes. To include it, set `OPENDATASCI_DEEP_LEARNING=true` (or `deep_learning: true` under `desktop:` in a config file) before the environment is built. It is required for the built-in **`deep-learning`** skill. It needs Linux, Windows, or macOS 14+ on Apple Silicon: PyTorch has no wheels for Intel Macs.

## GPUs and NPUs

Of the deep-learning frameworks, these can use your GPU:

| | PyTorch | JAX |
|---|---|---|
| Linux and WSL2, NVIDIA | GPU | GPU |
| macOS, Apple Silicon | GPU (`mps`) | CPU: JAX has no maintained plugin for Apple GPUs that works with current versions |
| Windows | CPU: PyPI has no GPU build for Windows; use WSL2 for an NVIDIA GPU | CPU |

**NPUs** run trained models, not training. With deep learning on, the agent can export a model to ONNX and run it on Apple's Neural Engine with ONNX Runtime (macOS), or on an Intel NPU with OpenVINO (Linux and Windows, with [Intel's driver](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-npu.html) installed). It installs these libraries when it needs them; the `deep-learning` skill covers how. Neither has been tested on a real NPU yet. What GPU access exposes: [Sandbox limits](../guides/sandbox-limits.md#gpu-access).

## Reference

::: opendatasci.python_env.base.BasePythonEnv
    options:
      show_root_heading: true
      show_source: false

::: opendatasci.python_env.desktop.DesktopPythonEnv
    options:
      show_root_heading: true
      show_source: false
      members: false

::: opendatasci.python_env.desktop.create_desktop_python_env
    options:
      show_root_heading: true
      show_source: false

::: opendatasci.python_env.requirements.trusted_packages
    options:
      show_root_heading: true
      show_source: false

::: opendatasci.python_env.requirements.untrusted_requirements
    options:
      show_root_heading: true
      show_source: false

::: opendatasci.python_env.base.PythonEnvSetupError
    options:
      show_root_heading: true
      show_source: false

::: opendatasci.python_env.requirements.UntrustedRequirementError
    options:
      show_root_heading: true
      show_source: false
