# Installation

## Requirements

- Python 3.12
- Linux, macOS or Windows. On Windows, [the agent's code isn't sandboxed](#windows) unless you use WSL2
- An API key for an LLM provider, or a model you serve yourself

## Install the package

```bash
pip install "open-data-sci[anthropic]"
```

This installs the Python SDK and the terminal app, with Claude as the model.

### Extras

OpenAI and OpenAI-compatible servers (e.g. vLLM) need no extra. Everything else does, and you can combine them:

| Extra | What it adds |
|-------|--------------|
| `anthropic` | Claude, from Anthropic |
| `gemini` | Google Gemini |
| `azure` | Azure OpenAI |
| `ollama` | Models served by Ollama |
| `aws` | AWS Bedrock, and the [AWS backends](../deploy/aws.md) (S3, DynamoDB, AgentCore) |
| `gcp` | Google Vertex AI |
| `a2a` | [Serve over A2A](../deploy/a2a.md) |

```bash
pip install open-data-sci             # OpenAI or an OpenAI-compatible server
pip install "open-data-sci[aws]"      # AWS Bedrock
pip install "open-data-sci[aws,a2a]"  # a service on AWS
```

If an extra is missing, the error names the command that installs it.

## System packages

The sandbox needs programs that `pip` can't install.

=== "macOS"

    ```bash
    brew install ripgrep
    ```

=== "Debian, Ubuntu"

    ```bash
    sudo apt-get install -y bubblewrap socat ripgrep
    ```

=== "Fedora"

    ```bash
    sudo dnf install -y bubblewrap socat ripgrep
    ```

=== "Arch"

    ```bash
    sudo pacman -S bubblewrap socat ripgrep
    ```

=== "Windows"

    ```powershell
    winget install --id Git.Git -e
    ```

    There is no sandbox on Windows: read [Windows](#windows) first.

## Set up the agent's Python environment

On the desktop, the agent's code runs in a [Python environment of its own](../guides/python-environment.md), with pandas, scikit-learn and the rest of the data science stack. **Build it once per machine.** Until you do, the agent can't run code.

```python
import asyncio

from opendatasci import OpenDataSciConfig
from opendatasci.python_env.desktop import create_desktop_python_env


async def main() -> None:
    config = OpenDataSciConfig()
    python_env = create_desktop_python_env(
        deep_learning=config.desktop.deep_learning,
        operating_system=config.operating_system,
    )
    await python_env.ensure(on_output=print)


asyncio.run(main())
```

It downloads the packages into `~/.opendatasci/pyenvs/default`, and returns at once if the environment is already there. Every workspace on the machine shares it.

You can skip this step and the system packages if you launch the terminal app (`opendatasci`) once: its setup wizard does both.

## Windows

!!! warning "On Windows, the agent's code is not sandboxed"
    Its commands and notebook cells run as you. They can read, change and delete anything your account can, credentials included, and reach any site. None of the [sandbox limits](../guides/sandbox-limits.md) apply. The API keys you give OpenDataSci aren't passed to them, but code could read the file they are saved in.

**We recommend WSL2**, which is Linux and so runs the agent's code in the sandbox:

1. In PowerShell as administrator, run `wsl --install`, then restart if asked. This installs Ubuntu on [WSL2](https://learn.microsoft.com/windows/wsl/install).
2. Open Ubuntu and follow the Linux instructions on this page there, Python 3.12 included.

WSL1 isn't enough. `wsl -l -v` shows which version a distribution uses, and `wsl --set-version <distribution> 2` converts it. Your Windows files are under `/mnt/c/`, but files kept in the Linux home folder are faster to work with.

**To run without a sandbox**, install [Git for Windows](https://git-scm.com/downloads/win), whose Git Bash runs the agent's commands. Computer use isn't available there.

## Next

Run your first analysis: [Quickstart](quickstart.md).
